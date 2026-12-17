"""Fixed batch 4 and 8 versions of the batch 1 models, with the same precision of every node and the same Q/DQ scales.

  export  export the FP32 model with --batch N, same settings as export_onnx.py
  fp16    ModelOpt's FP16 conversion with the node list AutoCast kept in FP32 in D1. AutoCast does not run again
  int8    ModelOpt's Q/DQ placement and FP16 conversion with the node list of a batch 1 variant (--record), then the
          activation scales of that variant are written in. Only one batch is run for the placement, its ranges are
          thrown away: entropy depends on the range of the first batch, so a new calibration would change the scales

  build   one engine (--index 1 to 3) of a batch N model with build_trt.py at the locked clock. Rows: results/D2_batch.jsonl
  latency latency.py with --batch N, clock locked
  check   100 fixed-seed val2017 images: each image through the batch N engine (in batches of N) and the batch 1 engine.
          Two engines never agree bit for bit, so the batch 1 engine's own second build is compared in the same way

fp16 and int8 compare the result with the batch 1 model: precision of every node, quantized tensors, scales and which
inputs are quantized. They stop if anything differs, except the few shape nodes the batch N export adds. --batch 1
tests the method itself. Writes engines/D2_batch/dfine-m_<tag>_b<N>.onnx and results/D2_batch_<tag>_b<N>.json.
"""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from common import DFINE_DIR, RESULTS_DIR, ROOT, now

OUT_DIR = ROOT / "engines" / "D2_batch"


def fp32_path(batch):
    return ROOT / "engines" / "dfine-m_fp32.onnx" if batch == 1 else OUT_DIR / f"dfine-m_fp32_b{batch}.onnx"


def export(batch):
    import torch

    from export_onnx import RawOutputs
    from pipeline import load_dfine

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = RawOutputs(load_dfine(str(DFINE_DIR / "configs/dfine/dfine_hgnetv2_m_coco.yml"), "data/weights/dfine_m_coco.pth")).eval()
    with torch.inference_mode():
        torch.onnx.export(model, (torch.rand(batch, 3, 640, 640),), str(fp32_path(batch)), opset_version=19, dynamo=False,
                          do_constant_folding=True, input_names=["images"], output_names=["pred_logits", "pred_boxes"])
    onnx.checker.check_model(onnx.load(str(fp32_path(batch))), full_check=True)
    print(fp32_path(batch))


def node_types(model):
    """Computing node -> element types of its floating-point inputs and outputs."""
    m = onnx.shape_inference.infer_shapes(model)
    kind = {v.name: v.type.tensor_type.elem_type for v in [*m.graph.value_info, *m.graph.input, *m.graph.output]}
    kind |= {t.name: t.data_type for t in m.graph.initializer}
    for n in m.graph.node:
        if n.op_type == "Constant" and n.attribute[0].name == "value":
            kind[n.output[0]] = n.attribute[0].t.data_type
    real = {onnx.TensorProto.FLOAT: "FP32", onnx.TensorProto.FLOAT16: "FP16"}
    out = {}
    for n in m.graph.node:
        if n.op_type not in ("Constant", "Cast", "QuantizeLinear", "DequantizeLinear"):
            types = {real[kind[t]] for t in [*n.input, *n.output] if kind.get(t) in real}
            if types:
                out[n.name] = [n.op_type, "+".join(sorted(types))]
    return out


def is_weight(model):
    """Test for tensors that are constants, also behind Identity and Cast nodes."""
    init = {t.name for t in model.graph.initializer} | {n.output[0] for n in model.graph.node if n.op_type == "Constant"}
    makes = {o: n for n in model.graph.node for o in n.output}

    def test(t):
        while t in makes and makes[t].op_type in ("Identity", "Cast"):
            t = makes[t].input[0]
        return t in init

    return test


def qdq(model):
    """Quantized tensor -> scale, and node -> which of its inputs come from a DequantizeLinear."""
    init = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    dq = {n.output[0] for n in model.graph.node if n.op_type == "DequantizeLinear"}
    # weights are named by a running number that the export changes, so they are compared as (op name of the reader, scale)
    q = {n.input[0]: init[n.input[1]] for n in model.graph.node if n.op_type == "QuantizeLinear"}
    weight = is_weight(model)
    act = {k: v for k, v in q.items() if not weight(k)}
    # ModelOpt gives Q and DQ a scale initializer each. Both are part of the comparison
    quantized = {n.output[0]: n.input[0] for n in model.graph.node if n.op_type == "QuantizeLinear"}
    act |= {f"{quantized[n.input[0]]} (DQ)": init[n.input[1]] for n in model.graph.node
            if n.op_type == "DequantizeLinear" and quantized[n.input[0]] in act}
    reads = {n.name: [t in dq for t in n.input] for n in model.graph.node if n.op_type != "Shape" and any(t in dq for t in n.input)}
    by_out = {n.output[0]: n for n in model.graph.node}
    weights = {}
    for n in model.graph.node:
        for i, t in enumerate(n.input):
            if t in dq:
                source = by_out[by_out[t].input[0]]
                if weight(source.input[0]):
                    weights[(n.name, i)] = init[source.input[1]]
    return act, weights, reads


def differences(new, ref, batch):
    a, b = node_types(new), node_types(ref)
    out = {"precision_differs": [[k, a[k], b[k]] for k in b if k in a and a[k] != b[k]],
           "only_in_batch1": [k for k in b if k not in a], "only_in_new": [k for k in a if k not in b]}
    (aa, wa, ra), (ab, wb, rb) = qdq(new), qdq(ref)
    same = lambda x, y: [str(k) for k in y if k not in x or not np.array_equal(x[k], y[k])] + [str(k) for k in x if k not in y]
    out |= {"activation_scales_differ": same(aa, ab), "weight_scales_differ": same(wa, wb),
            "quantized_inputs_differ": [k for k in set(ra) | set(rb) if ra.get(k) != rb.get(k)],
            "quantized_tensors": [len(aa) // 2 + len(wa), len(ab) // 2 + len(wb)],
            "q_and_dq_scale_unequal": [k for k in aa if not k.endswith(" (DQ)") and not np.array_equal(aa[k], aa[k + " (DQ)"])]}
    return out


def save(model, tag, batch, ref_path, extra):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"dfine-m_{tag}_b{batch}.onnx"
    onnx.save(model, str(path))
    onnx.checker.check_model(str(path))
    diff = differences(model, onnx.load(str(ref_path)), batch)
    record = {"date": now().isoformat(timespec="seconds"), "batch": batch, "output": str(path.relative_to(ROOT)),
              "output_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "batch1_model": str(ref_path), **extra, "against_batch1": diff}
    (RESULTS_DIR / f"D2_batch_{tag}_b{batch}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(diff, indent=1)[:3000])


def fp16(batch):
    from modelopt.onnx.autocast.convert import convert_to_f16

    d1 = json.loads((RESULTS_DIR / "autocast_D1.json").read_text())
    names = [n["node"] for n in d1["fp32_nodes"]]
    model = convert_to_f16(onnx.load(str(fp32_path(batch))), keep_io_types=True, nodes_to_exclude=[f"^{re.escape(n)}$" for n in names])
    save(model, "fp16_autocast", batch, ROOT / d1["output"], {"fp32_nodes_from": "results/autocast_D1.json", "fp32_nodes": len(names)})


def int8(batch, record):
    from importlib import import_module

    from d2_quantize import ImageReader
    from selection import pick

    mq = import_module("modelopt.onnx.quantization.quantize")
    rec = json.loads((RESULTS_DIR / record).read_text())
    full = json.loads((RESULTS_DIR / f"D2_quantize_{rec['calib_method']}-n{rec['calib_images']}.json").read_text())
    keep = set(rec["nodes_selected_names"])
    out_of = sorted(set(full["nodes_selected_names"]) - keep)

    class OneBatch(ImageReader):
        def load(self, i):
            parts = [ImageReader.load(self, k)["images"] for k in range(batch)]
            return {"images": np.concatenate(parts)}

    reader = OneBatch(pick("train2017", max(batch, 1), 0)[:1])
    reader.names = pick("train2017", batch, 0)
    reader.get_next = lambda served=[]: None if served else (served.append(1), reader.load(0))[1]
    with tempfile.TemporaryDirectory(prefix="d2_batch_") as tmp:
        source, made = shutil.copyfile(fp32_path(batch), Path(tmp) / "in.onnx"), Path(tmp) / "out.onnx"
        mq.quantize(str(source), calibration_method="max", calibration_data_reader=reader, output_path=str(made),
                    nodes_to_exclude=[f"^{re.escape(n)}$" for n in out_of])
        model = onnx.load(str(made))
    ref = onnx.load(str(ROOT / rec["output"]))
    scales = qdq(ref)[0]
    init = {t.name: t for t in model.graph.initializer}
    quantized = {n.output[0]: n.input[0] for n in model.graph.node if n.op_type == "QuantizeLinear"}
    weight = is_weight(model)
    for n in model.graph.node:
        tensor = n.input[0] if n.op_type == "QuantizeLinear" else quantized.get(n.input[0]) if n.op_type == "DequantizeLinear" else None
        if tensor in scales and not weight(tensor):  # the numbers in weight names differ between exports
            init[n.input[1]].CopyFrom(numpy_helper.from_array(scales[tensor], n.input[1]))
    tag = Path(rec["output"]).stem.removeprefix("dfine-m_")
    diff = differences(model, ref, batch)
    if diff["activation_scales_differ"] or diff["weight_scales_differ"] or diff["q_and_dq_scale_unequal"] or diff["quantized_inputs_differ"] or diff["precision_differs"]:
        raise SystemExit(f"the batch {batch} model does not match batch 1: {json.dumps(diff)[:1500]}")
    save(model, tag, batch, ROOT / rec["output"], {"scales_from": record, "nodes_without_qdq": out_of,
                                                  "calib_method": rec["calib_method"], "calib_images": rec["calib_images"]})


def rows():
    path = RESULTS_DIR / "D2_batch.jsonl"
    return [json.loads(x) for x in open(path)] if path.exists() else []


def variant(tag, batch):
    return f"{re.sub('^int8_|^fp16_', '', tag)}-bs{batch}"


def engine(tag, batch, index):
    ids = [r["run_id"] for r in rows() if f"tf32-on-{variant(tag, batch)}-b{index}_trt-build_" in r["run_id"]
           and r["status"] == "valid" and r["clock_mode"] == "locked"]
    if not ids:
        raise SystemExit(f"no valid engine: {tag} batch {batch} build {index}")
    return f"engines/{ids[-1]}.engine"


def build(tag, batch, index):
    import build_trt
    from d2_engine import with_calib_method

    rec = json.loads((RESULTS_DIR / f"D2_batch_{tag}_b{batch}.json").read_text())
    precision = tag.split("_")[0]
    method, seen = rec.get("calib_method"), []
    with_calib_method(build_trt, method, seen)
    build_trt.build(argparse.Namespace(
        onnx=rec["output"], experiment="D2_batch", model="dfine-m", precision=precision, tf32="on", variant=variant(tag, batch),
        builds=3, quant_method="modelopt-onnx-ptq" if precision == "int8" else "modelopt-autocast", calib_images=rec.get("calib_images"),
        profile_iters=0, clock_mode="locked", lock_mhz=2505,
        note=f"fixed batch {batch}, record results/D2_batch_{tag}_b{batch}.json, its output sha256 {rec['output_sha256']}."), index)
    side = ROOT / "engines" / f"{seen[0]}.json"
    side.write_text(json.dumps(json.loads(side.read_text()) | {"calib_method": method, "batch": batch}, indent=1) + "\n")


def latency(tag, batch, index):
    import sys

    import latency as shared
    from d2_engine import with_calib_method

    rec = json.loads((RESULTS_DIR / f"D2_batch_{tag}_b{batch}.json").read_text())
    with_calib_method(shared, rec.get("calib_method"))
    sys.argv = ["latency.py", "--backend", "tensorrt", "--engine", engine(tag, batch, index), "--experiment", "D2_batch",
                "--precision", tag.split("_")[0], "--tf32", "on", "--batch", str(batch), "--clock-mode", "locked", "--lock-mhz", "2505"]
    shared.main()


def check(tag, batch, one, two):
    """one, two: builds 1 and 2 of the same configuration at batch 1."""
    import torch
    from PIL import Image
    from scipy.optimize import linear_sum_assignment
    from torchvision.ops import box_iou

    from common import COCO_DIR
    from pipeline import TrtBackend, postprocess, preprocess
    from selection import pick

    many = engine(tag, batch, 1)
    sides = {"batch1": TrtBackend(one), "batch1_build2": TrtBackend(two), "batchN": TrtBackend(many)}
    n = 100 + (-100 % batch)  # whole batches. The extra images are run but not compared
    xs = []
    for name in pick("val2017", n, 0):
        with Image.open(COCO_DIR / "val2017" / name) as img:
            xs.append(preprocess(img))
    out = {k: [] for k in sides}
    for k, b in sides.items():
        size = batch if k == "batchN" else 1
        for i in range(0, n, size):
            with torch.inference_mode():
                logits, boxes = b(torch.stack(xs[i:i + size]).cuda())
            torch.cuda.synchronize()
            for j in range(size):
                out[k].append((logits[j].float().cpu(), boxes[j].float().cpu()))

    def compare(a, b):
        top_l = top_b = 0.0
        found = total = extra = bad = 0
        for (la, ba), (lb, bb) in list(zip(a, b))[:100]:
            bad += int((~torch.isfinite(lb)).sum() + (~torch.isfinite(bb)).sum())
            cost = (ba[:, None] - bb[None]).abs().amax(-1) + (la[:, None] - lb[None]).abs().amax(-1)
            _, j = linear_sum_assignment(cost.numpy())
            conf = la.sigmoid().amax(-1) >= 0.3
            if conf.any():
                top_l = max(top_l, float((la - lb[j]).abs()[conf].max()))
                top_b = max(top_b, float((ba - bb[j]).abs()[conf].max()))
            size = torch.tensor([[640, 640]])
            (ca, xa, sa), (cb, xb, sb) = ([t[0] for t in postprocess(l[None], x[None], size)] for l, x in ((la, ba), (lb, bb)))
            hit = lambda c1, x1, s1, c2, x2, s2: ((box_iou(x1[s1 >= 0.5], x2) >= 0.9) & (c1[s1 >= 0.5][:, None] == c2[None])
                                                  & ((s1[s1 >= 0.5][:, None] - s2[None]).abs() <= 0.05)).any(1)
            h = hit(ca, xa, sa, cb, xb, sb)
            found, total = found + int(h.sum()), total + len(h)
            extra += int((~hit(cb, xb, sb, ca, xa, sa)).sum())
        return {"detections_batch1": total, "found_again": found, "new_detections": extra, "non_finite": bad,
                "max_logit_diff_confident": top_l, "max_box_diff_confident": top_b}

    row = {"date": now().isoformat(timespec="seconds"), "tag": tag, "batch": batch, "images": 100, "seed": 0,
           "status": "valid", "engine_batchN": many, "engine_batch1": one, "engine_batch1_build2": two,
           "rule": "detection with score >= 0.5 found again: same class, IoU >= 0.9, score within 0.05",
           "batchN_against_batch1": compare(out["batch1"], out["batchN"]),
           "batch1_build2_against_batch1": compare(out["batch1"], out["batch1_build2"])}
    with open(RESULTS_DIR / "D2_batch_check.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["export", "fp16", "int8", "build", "latency", "check"])
    p.add_argument("--batch", type=int, choices=[1, 4, 8], required=True)
    p.add_argument("--record", help="int8: quantization record in results/ of the batch 1 variant")
    p.add_argument("--tag", help="fp16_autocast or int8_<variant>")
    p.add_argument("--index", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--batch1-engines", nargs=2, help="check: builds 1 and 2 of the same configuration at batch 1")
    args = p.parse_args()
    if args.step in ("build", "latency"):
        {"build": build, "latency": latency}[args.step](args.tag, args.batch, args.index)
    elif args.step == "check":
        check(args.tag, args.batch, *args.batch1_engines)
    elif args.step == "export":
        if args.batch == 1:
            p.error("batch 1 is the D1 export")
        export(args.batch)
    elif args.step == "fp16":
        fp16(args.batch)
    else:
        int8(args.batch, args.record)


if __name__ == "__main__":
    main()
