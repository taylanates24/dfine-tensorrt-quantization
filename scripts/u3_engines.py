"""U3: D-FINE-M engines at 1920x1088 with a fixed batch of 2, made like the batch 1 engines of D2b, and their model-only latency.

  export   the FP32 model with batch 2: D2b's load_model (eval_spatial_size [1088, 1920], anchors and position embedding
           checked against an own calculation), torch.onnx.export as D2b, ONNX Runtime (CPU) against PyTorch on 4 val2017
           images in 2 batches of 2, node names against D2b's batch 1 export. engines/U3/, results/U3_export.json
  fp16     ModelOpt's FP16 conversion with the 73 nodes AutoCast kept in FP32 in D1 (results/autocast_D1.json), as D2b and
           d2_batch.py. Compared with D2b's FP16 model node by node. results/U3_fp16.json
  int8     d2_batch.py's method: ModelOpt's Q/DQ placement on the batch 2 model with the nodes D2 final leaves out
           (everything the full 1920 calibration of D4 quantizes minus what D2b's D2 final model quantizes), one batch of 2
           train2017 images for the placement only, then every activation scale is copied from D2b's D2 final model. No new
           calibration. Stops if a precision, scale or quantized input differs from batch 1. results/U3_int8.json
  build    one engine build (--index 1 to 3) at the locked clock with build_trt.py, rows in results/U3.jsonl
  latency  latency.py (model-only, its CUDA Graph column, end-to-end) of one engine, with the 1920x1088 pre-processing of
           D2b and --batch of the engine. Rows in results/U3.jsonl
  round    latency of the batch 1 (D2b) and batch 2 engines, FP16 and INT8, build 1, 2, 3 in turn, one session
  check    build 1: each of the 200 U1 frames through the batch 1 engine and, in pairs, through the batch 2 engine, with
           b0's CPU pre-processing; outputs compared per frame with D2's rule. Batch 1's build 2 against build 1 beside it.
           results/U3_engine_check.jsonl
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from common import RESULTS_DIR, ROOT, now, repo_commit

EXPERIMENT = "U3"
BATCH = 2
HI = "1920x1088"
OUT_DIR = ROOT / "engines" / "U3"
FP32 = OUT_DIR / f"dfine-m_{HI}_fp32_b{BATCH}.onnx"
FP16 = OUT_DIR / f"dfine-m_{HI}_fp16_b{BATCH}.onnx"
D2_FINAL = "encoder-decoder-noattn-nocoord-entropy-n500"
INT8 = OUT_DIR / f"dfine-m_int8_{HI}-{D2_FINAL}_b{BATCH}.onnx"
D2B_INT8_RECORD = f"D2b_quantize_{HI}-{D2_FINAL}.json"
FULL_1920_RECORD = f"D4_quantize_{HI}-entropy-n500.json"
LOCK_MHZ = 2505


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export(args):
    import onnx
    import onnxruntime as ort
    import torch
    from PIL import Image

    from common import COCO_DIR
    from d2b_run import HEIGHT, WIDTH, load_model, preprocess
    from export_onnx import RawOutputs
    from selection import pick

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    net, info = load_model()
    model = RawOutputs(net).eval()
    with torch.inference_mode():
        torch.onnx.export(model, (torch.rand(BATCH, 3, HEIGHT, WIDTH),), str(FP32), opset_version=19, dynamo=False,
                          do_constant_folding=True, input_names=["images"], output_names=["pred_logits", "pred_boxes"])
    m = onnx.load(str(FP32))
    onnx.checker.check_model(m, full_check=True)
    one = onnx.load(str(ROOT / "engines/D2b/dfine-m_1920x1088_fp32.onnx"))
    names = lambda g: [(n.op_type, n.name) for n in g.graph.node]
    s = ort.InferenceSession(str(FP32), providers=["CPUExecutionProvider"])
    diffs = []
    files = pick("val2017", 4, 0)
    for i in range(0, 4, BATCH):
        xs = []
        for name in files[i:i + BATCH]:
            with Image.open(COCO_DIR / "val2017" / name) as img:
                xs.append(preprocess(img))
        x = torch.stack(xs)
        with torch.inference_mode():
            a = model(x)
        b = s.run(None, {"images": x.contiguous().numpy()})
        for j, name in enumerate(files[i:i + BATCH]):
            conf = (a[0][j].sigmoid().amax(-1) >= 0.3).numpy()
            diffs.append({"image": name, "position_in_batch": j, "confident": int(conf.sum()),
                          "max_logit_diff": float(np.abs(a[0][j].numpy() - b[0][j])[conf].max(initial=0)),
                          "max_box_diff": float(np.abs(a[1][j].numpy() - b[1][j])[conf].max(initial=0))})
    a_names, b_names = names(m), names(one)
    info |= {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "batch": BATCH,
             "file": str(FP32.relative_to(ROOT)), "sha256": sha(FP32), "nodes": len(m.graph.node), "nodes_batch1": len(one.graph.node),
             "node_names_only_here": [n for n in a_names if n not in b_names][:20],
             "node_names_only_in_batch1": [n for n in b_names if n not in a_names][:20],
             "onnx_against_pytorch_cpu": diffs}
    (RESULTS_DIR / f"{EXPERIMENT}_export.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps({k: v for k, v in info.items() if k != "onnx_against_pytorch_cpu"}, indent=1), json.dumps(diffs, indent=1))


def fp16(args):
    import onnx
    from modelopt.onnx.autocast.convert import convert_to_f16

    from d2_batch import differences

    check_export()
    d1 = json.loads((RESULTS_DIR / "autocast_D1.json").read_text())
    names = [n["node"] for n in d1["fp32_nodes"]]
    source = onnx.load(str(FP32))
    have = {n.name for n in source.graph.node}
    model = convert_to_f16(source, keep_io_types=True, nodes_to_exclude=[f"^{re.escape(n)}$" for n in names])
    onnx.save(model, str(FP16))
    onnx.checker.check_model(str(FP16))
    diff = differences(model, onnx.load(str(ROOT / "engines/D2b/dfine-m_1920x1088_fp16.onnx")), BATCH)
    info = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "batch": BATCH, "file": str(FP16.relative_to(ROOT)),
            "sha256": sha(FP16), "source": str(FP32.relative_to(ROOT)), "source_sha256": sha(FP32),
            "fp32_nodes_from": "results/autocast_D1.json", "fp32_nodes": len(names),
            "names_not_in_this_graph": [n for n in names if n not in have], "against_d2b_batch1_fp16": diff}
    (RESULTS_DIR / f"{EXPERIMENT}_fp16.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1)[:3000])
    if diff["precision_differs"]:
        raise SystemExit("a node has another precision than in D2b's batch 1 FP16 model")


def check_export():
    info = json.loads((RESULTS_DIR / f"{EXPERIMENT}_export.json").read_text())
    if sha(FP32) != info["sha256"]:
        raise SystemExit(f"{FP32} is not the exported file")


def int8(args):
    """d2_batch.int8 with the 1920x1088 records and pre-processing."""
    import onnx
    from importlib import import_module

    from onnx import numpy_helper
    from PIL import Image

    from common import COCO_DIR
    from d2_batch import differences, is_weight, qdq
    from d2b_run import preprocess
    from selection import pick

    check_export()
    mq = import_module("modelopt.onnx.quantization.quantize")
    rec = json.loads((RESULTS_DIR / D2B_INT8_RECORD).read_text())
    full = json.loads((RESULTS_DIR / FULL_1920_RECORD).read_text())
    keep = set(rec["nodes_selected_names"])
    out_of = sorted(set(full["nodes_selected_names"]) - keep)
    names = pick("train2017", BATCH, 0)

    def batch():
        xs = []
        for n in names:
            with Image.open(COCO_DIR / "train2017" / n) as img:
                xs.append(preprocess(img)[None].numpy())
        return {"images": np.concatenate(xs)}

    from onnxruntime.quantization.calibrate import CalibrationDataReader

    class OneBatch(CalibrationDataReader):
        """One batch for ModelOpt's placement run. Its ranges are replaced by D2b's scales below."""

        def __init__(self):
            super().__init__()
            self.served = False

        def get_first(self):
            return batch()

        def get_next(self):
            if self.served:
                return None
            self.served = True
            return batch()

        def rewind(self):
            self.served = False

    with tempfile.TemporaryDirectory(prefix="u3_int8_") as tmp:
        source, made = shutil.copyfile(FP32, Path(tmp) / "in.onnx"), Path(tmp) / "out.onnx"
        mq.quantize(str(source), calibration_method="max", calibration_data_reader=OneBatch(), output_path=str(made),
                    nodes_to_exclude=[f"^{re.escape(n)}$" for n in out_of])
        model = onnx.load(str(made))
    ref = onnx.load(str(ROOT / rec["output"]))
    if sha(ROOT / rec["output"]) != rec["output_sha256"]:
        raise SystemExit(f"{rec['output']} is not the model of {D2B_INT8_RECORD}")
    scales = qdq(ref)[0]
    init = {t.name: t for t in model.graph.initializer}
    quantized = {n.output[0]: n.input[0] for n in model.graph.node if n.op_type == "QuantizeLinear"}
    weight = is_weight(model)
    copied = 0
    for n in model.graph.node:
        tensor = n.input[0] if n.op_type == "QuantizeLinear" else quantized.get(n.input[0]) if n.op_type == "DequantizeLinear" else None
        if tensor in scales and not weight(tensor):
            init[n.input[1]].CopyFrom(numpy_helper.from_array(scales[tensor], n.input[1]))
            copied += 1
    diff = differences(model, ref, BATCH)
    bad = {k: diff[k] for k in ("activation_scales_differ", "weight_scales_differ", "q_and_dq_scale_unequal",
                                "quantized_inputs_differ", "precision_differs") if diff[k]}
    if bad:
        raise SystemExit(f"the batch {BATCH} model does not match batch 1: {json.dumps(bad)[:1500]}")
    onnx.save(model, str(INT8))
    onnx.checker.check_model(str(INT8))
    info = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "batch": BATCH, "output": str(INT8.relative_to(ROOT)),
            "output_sha256": sha(INT8), "source": str(FP32.relative_to(ROOT)), "source_sha256": sha(FP32),
            "batch1_model": rec["output"], "scales_from": D2B_INT8_RECORD, "nodes_left_out": out_of, "nodes_left_out_from": FULL_1920_RECORD,
            "placement_images": names, "scale_initializers_copied": copied, "calib_method": rec["calib_method"],
            "calib_images": rec["calib_images"], "against_batch1": diff}
    (RESULTS_DIR / f"{EXPERIMENT}_int8.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(diff, indent=1)[:3000])


def variant(precision):
    return f"{HI}-autocast-bs{BATCH}" if precision == "fp16" else f"{HI}-{D2_FINAL}-bs{BATCH}"


def build(args):
    import build_trt
    from d2_engine import with_calib_method

    record = RESULTS_DIR / f"{EXPERIMENT}_{args.precision}.json"
    rec = json.loads(record.read_text())
    path = ROOT / (rec["output"] if args.precision == "int8" else rec["file"])
    if sha(path) != (rec["output_sha256"] if args.precision == "int8" else rec["sha256"]):
        raise SystemExit(f"{path} is not the model of {record.name}")
    method, seen = rec.get("calib_method") if args.precision == "int8" else None, []
    with_calib_method(build_trt, method, seen)
    build_trt.build(argparse.Namespace(
        onnx=str(path.relative_to(ROOT)), experiment=EXPERIMENT, model="dfine-m", precision=args.precision, tf32="on",
        variant=variant(args.precision), builds=3,
        quant_method="modelopt-onnx-ptq" if args.precision == "int8" else "modelopt-autocast",
        calib_images=rec.get("calib_images") if args.precision == "int8" else None, profile_iters=0, clock_mode="locked",
        lock_mhz=LOCK_MHZ, note=f"fixed batch {BATCH}, input {HI}, record results/{record.name}, model sha256 {sha(path)}."), args.index)
    side = ROOT / "engines" / f"{seen[0]}.json"
    side.write_text(json.dumps(json.loads(side.read_text()) | {"calib_method": method, "batch": BATCH}, indent=1) + "\n")


def engines(precision, batch):
    """Builds 1 to 3: D2b's batch 1 engines or the U3 batch 2 engines."""
    import d4_run

    if batch == 1:
        return d4_run.group("fp16-1920" if precision == "fp16" else "d2final-1920")
    return d4_run.builds(variant(precision), f"{EXPERIMENT}.jsonl", precision)


def latency(args):
    import d4_run
    import latency as shared

    from d2_engine import with_calib_method

    info = json.loads((ROOT / args.engine).with_suffix(".json").read_text())
    if info.get("clock_mode") not in ("locked", None):
        raise SystemExit("engine was not built at the locked clock")
    batch = info.get("batch", 1)
    with_calib_method(shared, info.get("calib_method"))
    d4_run.use_1920_preprocess(shared)
    sys.argv = ["latency.py", "--backend", "tensorrt", "--engine", args.engine, "--experiment", EXPERIMENT, "--batch", str(batch),
                "--precision", info["precision"], "--tf32", "on", "--clock-mode", "locked", "--lock-mhz", str(LOCK_MHZ),
                "--note", args.note]
    shared.main()


def round_(args):
    rid = now().strftime("%Y%m%d-%H%M%S")
    plan = [(p, b, engines(p, b)) for p in ("fp16", "int8") for b in (1, BATCH)]
    for p, b, es in plan:
        if len(es) != 3:
            raise SystemExit(f"{p} batch {b}: {len(es)} builds, 3 needed")
    for i in range(3):
        for p, b, es in plan:
            cmd = [sys.executable, "scripts/u3_engines.py", "latency", "--engine", es[i],
                   "--note", f"{p}-b{b}, build {i + 1}. U3 latency round {rid}, batch 1 and 2 engines in turn."]
            print(now().strftime("%H:%M:%S"), " ".join(cmd[1:]), flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)


def check(args):
    """Engine level: batch 2 against batch 1 per frame, and batch 1 build 2 against build 1, D2's rule, 200 U1 frames."""
    import torch
    from PIL import Image

    import u1_run
    from pipeline import TrtBackend, postprocess

    frames = u1_run.load_frames()
    size = torch.tensor([[u1_run.FRAME_W, u1_run.FRAME_H]])
    one, two = engines(args.precision, 1), engines(args.precision, BATCH)

    def run(engine, batch):
        b = TrtBackend(engine)
        out = []
        with torch.inference_mode():
            for i in range(0, len(frames), batch):
                x = torch.stack([u1_run.d2b_preprocess(Image.fromarray(f)) for f in frames[i:i + batch]])
                logits, boxes = b(x.cuda())
                labels, bx, scores = postprocess(logits.float().cpu(), boxes.float().cpu(), size.repeat(batch, 1))
                out += [(labels[j], bx[j], scores[j]) for j in range(batch)]
        del b
        torch.cuda.empty_cache()
        return out

    ref, ref2, b2 = run(one[0], 1), run(one[1], 1), run(two[0], BATCH)
    row = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "experiment": EXPERIMENT,
           "precision": args.precision, "frames": len(frames), "pre_processing": "b0 of U1 (d2b_run.preprocess, CPU)",
           "rule": "detection with score >= 0.5 found again: same class, IoU >= 0.9, score within 0.05",
           "engine_batch1": one[0], "engine_batch1_build2": one[1], "engine_batch2": two[0],
           "batch2_against_batch1": u1_run.compare(ref, b2), "batch1_build2_against_batch1": u1_run.compare(ref, ref2),
           "batch2_same_bytes_as_batch1_frames": sum(all(torch.equal(a, b) for a, b in zip(x, y)) for x, y in zip(ref, b2)),
           "status": "valid"}
    with open(RESULTS_DIR / f"{EXPERIMENT}_engine_check.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["export", "fp16", "int8", "build", "latency", "round", "check"])
    p.add_argument("--precision", choices=["fp16", "int8"])
    p.add_argument("--index", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--engine")
    p.add_argument("--note", default="")
    args = p.parse_args()
    {"export": export, "fp16": fp16, "int8": int8, "build": build, "latency": latency, "round": round_, "check": check}[args.step](args)


if __name__ == "__main__":
    main()
