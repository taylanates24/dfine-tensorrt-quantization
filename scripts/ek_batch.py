"""EK step 2: speed of FP16, INT8 D2 final and fp8-fp16 at fixed batch 4 and 8, 640x640 and 1920x1088 (D2's batch method).

D2's method (scripts/d2_batch.py): the batch N model has the same precision of every node and the same Q/DQ scales as the batch 1 model,
the engine is built with a fixed batch N at the locked clock, latency is latency.py --batch N (model-only, time per batch). Here the
time per frame is the batch time divided by N, with and without a CUDA Graph.

  onnx     batch N model of a configuration (fp16 | int8 | fp8): the batch 1 model with the input batch dimension set to N, no new
           quantization; stops if the Q/DQ counts, scales or quantized inputs differ from batch 1
  verify   the batch N and the batch 1 model in ONNX Runtime on N images: outputs of image i must agree
  build    one build (--index 1 to 3), rows results/EK.jsonl
  round    one session in turn over builds 1 to 3 of every member of a size and batch: latency.py --batch N, then the graph measurement
  Every member is rebuilt here from its batch 1 model (D2's batch engines are not reused), 3 builds each.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from importlib import import_module
from pathlib import Path

import numpy as np

import d2_batch
from common import COCO_DIR, RESULTS_DIR, ROOT, now, repo_commit

EXP = "EK"
HI = "1920x1088"
OUT = ROOT / "engines" / "EK_batch"
LOCK = 2505
IMAGES = 8  # distinct images per measurement (latency.py --images), the same for every member, batch and size (Taylan, 2026-12-20)
D2_FINAL = "encoder-decoder-noattn-nocoord-entropy-n500"
D2_INT8_TAG = "int8_" + D2_FINAL
PY = Path(sys.executable)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tag(config, size, batch):
    return f"{config}-{size}-bs{batch}"


def record_path(config, size, batch):
    return RESULTS_DIR / f"{EXP}_batch_{config}-{size}_b{batch}.json"


def refs(config, size):
    """The batch 1 model of a configuration: (path, record or None)."""
    if config == "fp16":
        return (ROOT / json.loads((RESULTS_DIR / "autocast_D1.json").read_text())["output"] if size == 640
                else ROOT / json.loads((RESULTS_DIR / "F1920c_fp16.json").read_text())["file"])
    if config == "int8":
        name = f"D2_kademeli_quantize_{D2_FINAL}.json" if size == 640 else f"F1920c_quantize_f1920-{HI}-{D2_FINAL}.json"
        return ROOT / json.loads((RESULTS_DIR / name).read_text())["output"]
    name = "FP8_mix_fp8-fp16.json" if size == 640 else f"FP8_mix_f1920-{HI}-fp8-fp16.json"
    return ROOT / json.loads((RESULTS_DIR / name).read_text())["output"]


def batchify(model, batch):
    """The batch 1 model with the batch dimension of its input set to N. Nothing else changes: the Q/DQ places and scales, the weights and every
    node stay as in batch 1. Stale shapes of intermediate tensors (value_info) are dropped, the parser infers them again."""
    from onnx import numpy_helper

    del model.graph.value_info[:]
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = batch
    # GatherElements does not broadcast: its data input (the anchors, [1, A, 4]) must have the batch dimension of the indices. The anchors are a
    # constant, so the same rows are repeated N times. Nothing else of the graph is touched.
    init = {t.name: t for t in model.graph.initializer}
    prod = {o: n for n in model.graph.node for o in n.output}
    repeated = []
    for n in model.graph.node:
        if n.op_type == "GatherElements":
            t = n.input[0]
            while t not in init and t in prod and prod[t].op_type in ("Cast", "Identity"):
                t = prod[t].input[0]
            if t in init and init[t].dims and init[t].dims[0] == 1:
                a = numpy_helper.to_array(init[t])
                init[t].CopyFrom(numpy_helper.from_array(np.repeat(a, batch, axis=0), t))
                repeated.append(t)
    model.graph.doc_string = f"batch {batch}: anchors repeated {batch} times for {sorted(set(repeated))}"
    for o in model.graph.output:
        o.type.tensor_type.shape.dim[0].Clear()
    return model


def qdq_facts(model):
    """Numbers to compare with batch 1: Q and DQ node counts, activation scales, weight scales."""
    import d2_batch

    act, weights, reads = d2_batch.qdq(model)
    return {"q_nodes": sum(n.op_type == "QuantizeLinear" for n in model.graph.node), "dq_nodes": sum(n.op_type == "DequantizeLinear" for n in model.graph.node),
            "activation_scales": len(act), "weight_scales": len(weights), "nodes_reading_dq": len(reads)}, act, weights, reads


def make_onnx(args):
    """Batch N model from the batch 1 model of the same configuration (Taylan, 2026-12-20): no new quantization, so Q/DQ places and scales are
    those of batch 1. The check compares counts, every scale and the nodes that read a DQ output."""
    import onnx

    OUT.mkdir(parents=True, exist_ok=True)
    config, size, batch = args.config, args.size, args.batch
    refp = refs(config, size)
    ref = onnx.load(str(refp))
    model = batchify(onnx.load(str(refp)), batch)
    a, act_a, w_a, r_a = qdq_facts(model)
    b, act_b, w_b, r_b = qdq_facts(ref)
    same = lambda x, y: all(k in y and np.array_equal(x[k], y[k]) for k in x) and set(x) == set(y)
    check = {"counts_batchN": a, "counts_batch1": b, "same_counts": a == b, "all_activation_scales_equal": same(act_a, act_b),
             "all_weight_scales_equal": same(w_a, w_b), "same_quantized_inputs": r_a == r_b,
             "constants_repeated": model.graph.doc_string, "nodes_batchN": len(model.graph.node), "nodes_batch1": len(ref.graph.node),
             "node_precision_differs": [k for k, v in d2_batch.node_types(model).items() if d2_batch.node_types(ref).get(k) != v][:20]}
    if not (check["same_counts"] and check["all_activation_scales_equal"] and check["all_weight_scales_equal"] and check["same_quantized_inputs"]
            and not check["node_precision_differs"]):
        raise SystemExit(f"the batch {batch} model does not match batch 1: {json.dumps(check)[:2000]}")
    path = OUT / f"dfine-m_{config}-{size}_b{batch}.onnx"
    onnx.save(model, str(path))
    onnx.checker.check_model(str(path))
    rec = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "config": config, "size": size, "batch": batch,
           "method": "batch 1 Q/DQ model, input batch dimension set to N, no new quantization",
           "output": os.path.relpath(path, ROOT), "output_sha256": sha(path), "batch1_model": os.path.relpath(refp, ROOT), "batch1_model_sha256": sha(refp),
           "check": check}
    record_path(config, size, batch).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(check, indent=1))


def detections(l1, b1, lb, bb):
    """D2's rule (d2_batch.check): a detection with score >= 0.5 of batch 1 is found again when the batch N output has one of the same class, IoU >= 0.9
    and a score within 0.05. Also the other way round (new detections). Boxes are normalized cx, cy, w, h; one detection per query (best class)."""
    import torch
    from torchvision.ops import box_iou

    def dets(l, b):
        sc = torch.tensor(l).sigmoid()
        s, c = sc.max(-1)
        bx = torch.tensor(b)
        xy = torch.cat([bx[:, :2] - bx[:, 2:] / 2, bx[:, :2] + bx[:, 2:] / 2], -1)
        k = s >= 0.5
        return c[k], xy[k], s[k]

    def hit(a, b):
        (c1, x1, s1), (c2, x2, s2) = a, b
        if len(c1) == 0:
            return torch.zeros(0, dtype=torch.bool)
        if len(c2) == 0:
            return torch.zeros(len(c1), dtype=torch.bool)
        return ((box_iou(x1, x2) >= 0.9) & (c1[:, None] == c2[None]) & ((s1[:, None] - s2[None]).abs() <= 0.05)).any(1)

    a, b = dets(l1, b1), dets(lb, bb)
    h = hit(a, b)
    return {"detections_batch1": len(a[0]), "found_again": int(h.sum()), "new_detections": int((~hit(b, a)).sum())}


def verify(args):
    """Run the batch N model and the batch 1 model in ONNX Runtime (CUDA provider) on the same N images; the outputs of image i must agree."""
    import onnxruntime as ort
    from PIL import Image

    from selection import pick

    rec = json.loads(record_path(args.config, args.size, args.batch).read_text())
    if args.size == 1920:
        from d2b_run import preprocess
    else:
        from pipeline import preprocess
    xs = []
    for n in pick("val2017", args.batch, 0):
        with Image.open(COCO_DIR / "val2017" / n) as img:
            xs.append(preprocess(img)[None].numpy())
    ort.preload_dlls()
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL  # as d2_diag.py: the Q/DQ model is run as it is
    sb = ort.InferenceSession(str(ROOT / rec["output"]), so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    s1 = ort.InferenceSession(str(ROOT / rec["batch1_model"]), so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    ob = sb.run(None, {"images": np.concatenate(xs)})
    o1 = [s1.run(None, {"images": x}) for x in xs]
    from scipy.optimize import linear_sum_assignment

    # the 300 queries of two runs agree up to a permutation of the low-score ones (ties of the top-k), so every query of the batch N output is
    # matched to one of the batch 1 output (assignment on the box and logit distance), as D2's batch check does; compared are the confident ones
    worst, conf_n = {"logits": 0.0, "boxes": 0.0}, 0
    det = {"detections_batch1": 0, "found_again": 0, "new_detections": 0}
    for i in range(args.batch):
        lb, bb, l1, b1 = ob[0][i], ob[1][i], o1[i][0][0], o1[i][1][0]
        cost = np.abs(bb[:, None] - b1[None]).max(-1) + np.abs(lb[:, None] - l1[None]).max(-1)
        _, j = linear_sum_assignment(cost)
        conf = (1 / (1 + np.exp(-lb.max(-1)))) >= 0.3
        conf_n += int(conf.sum())
        det_i = detections(l1, b1, lb, bb)
        for k, v in det_i.items():
            det[k] += v
        if conf.any():
            worst["logits"] = max(worst["logits"], float(np.abs(lb - l1[j])[conf].max()))
            worst["boxes"] = max(worst["boxes"], float(np.abs(bb - b1[j])[conf].max()))
    out = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "config": args.config, "size": args.size, "batch": args.batch,
           "runtime": "ONNX Runtime 1.30 CUDA provider", "images": args.batch, "output_shapes": [list(o.shape) for o in ob],
           "rule": "queries with a score >= 0.3, matched one to one by assignment", "confident_queries": conf_n,
           "max_abs_diff_logits": worst["logits"], "max_abs_diff_boxes": worst["boxes"],
           "detections": det}
    # quantized models are not bit-stable (D2 report 2.4: batch 1's own second build differs as much), so the pass rule is D2's detection rule
    out["passed"] = det["found_again"] >= 0.9 * det["detections_batch1"] and det["new_detections"] <= 0.1 * max(det["detections_batch1"], 1)
    rec["verify"] = out
    record_path(args.config, args.size, args.batch).write_text(json.dumps(rec, indent=1) + "\n")
    print(out)
    if not out["passed"]:
        raise SystemExit("the batch N model differs from batch 1")


def rows():
    path = RESULTS_DIR / f"{EXP}.jsonl"
    return [json.loads(x) for x in open(path)] if path.exists() else []


def engine(config, size, batch, index):
    ids = [r["run_id"] for r in rows() if f"_tf32-on-{tag(config, size, batch)}-b{index}_trt-build_" in r["run_id"] and r["status"] == "valid" and r["clock_mode"] == "locked"]
    if not ids:
        raise SystemExit(f"no valid engine: {tag(config, size, batch)} build {index}")
    return f"engines/{ids[-1]}.engine"


def build(args):
    import build_trt
    from d2_engine import with_calib_method

    rec = json.loads(record_path(args.config, args.size, args.batch).read_text())
    if sha(ROOT / rec["output"]) != rec["output_sha256"]:
        raise SystemExit("the model changed")
    precision = {"fp16": "fp16", "int8": "int8", "fp8": "fp8"}[args.config]
    method = {"fp16": None, "int8": "entropy", "fp8": "max"}[args.config]
    seen = []
    with_calib_method(build_trt, method, seen)
    build_trt.build(argparse.Namespace(
        onnx=rec["output"], experiment=EXP, model="dfine-m", precision=precision, tf32="on", variant=tag(args.config, args.size, args.batch), builds=3,
        quant_method={"fp16": "modelopt-autocast", "int8": "modelopt-onnx-ptq", "fp8": "modelopt-onnx-ptq-fp8"}[args.config],
        calib_images=None if args.config == "fp16" else 500, profile_iters=0, clock_mode="locked", lock_mhz=LOCK,
        note=f"fixed batch {args.batch}, input {args.size}, record results/{record_path(args.config, args.size, args.batch).name}, its output sha256 {rec['output_sha256']}."),
        args.index)
    side = ROOT / "engines" / f"{seen[0]}.json"
    side.write_text(json.dumps(json.loads(side.read_text()) | {"calib_method": method, "batch": args.batch}, indent=1) + "\n")


def batch_of(engine_path):
    return json.loads((ROOT / engine_path).with_suffix(".json").read_text()).get("batch") or 1


def size_of(engine_path):
    """The variant tag of these engines is <config>-<size>-bs<N> (no 1920x1088 in the name)."""
    return 1920 if re.search(r"-1920-bs\d", Path(engine_path).name) else 640


def latency_step(args):
    import latency as shared
    from d2_engine import with_calib_method

    info = json.loads((ROOT / args.engine).with_suffix(".json").read_text())
    with_calib_method(shared, info.get("calib_method"))
    if size_of(args.engine) == 1920:
        import d4_run

        d4_run.use_1920_preprocess(shared)
    sys.argv = ["latency.py", "--backend", "tensorrt", "--engine", args.engine, "--experiment", EXP, "--precision", info["precision"], "--tf32", "on",
                "--batch", str(args.batch), "--images", str(IMAGES), "--clock-mode", "locked", "--lock-mhz", str(LOCK), "--note", args.note]
    shared.main()


def graph_step(args):
    """d4b_run.graph with inputs of N images per call, as latency.py --batch N --images 8 builds them (8 tensors, image i to i + N - 1)."""
    import d4b_run

    def inputs(size):
        import torch
        from PIL import Image

        import latency

        if size == 1920:
            import d4_run

            d4_run.use_1920_preprocess(latency)
        files = sorted((COCO_DIR / "val2017").glob("*.jpg"))[:IMAGES]
        pil = [Image.open(f).convert("RGB") for f in files]
        return [torch.stack([latency.preprocess(pil[(i + j) % len(pil)]) for j in range(args.batch)]).cuda() for i in range(len(pil))]

    d4b_run.EXPERIMENT = EXP
    d4b_run.size_of = size_of  # d4b_run looks for 1920x1088 in the engine name, these engines are named -1920-bsN
    d4b_run.inputs = inputs
    d4b_run.graph(args)


def py(*cmd):
    print(now().strftime("%H:%M:%S"), " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(PY), *map(str, cmd)], cwd=ROOT, check=True, env=os.environ | {"PYTHONNOUSERSITE": "1"})


def round_(args):
    plan = [(c, [engine(c, args.size, args.batch, i) for i in (1, 2, 3)]) for c in ("fp16", "int8", "fp8")]
    rid = now().strftime("%Y%m%d-%H%M%S")
    note = f"EK batch round {rid}, size {args.size}, batch {args.batch}, engines measured in turn, " + ("graph measurement only (plain and graph)." if args.graph_only else "latency.py then graph.")
    for i in range(3):
        for c, es in plan:
            name = f"{c}-{args.size}-bs{args.batch}"
            if not args.graph_only:  # latency.py also times the end-to-end path with CPU pre-processing of N frames per call, too slow at 1920 x 8 (see the report)
                py("scripts/ek_batch.py", "latency", "--engine", es[i], "--batch", args.batch, "--note", f"{name}, build {i + 1}. {note}")
            py("scripts/ek_batch.py", "graph", "--engine", es[i], "--batch", args.batch, "--config", name, "--build", i + 1, "--round", rid)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["onnx", "verify", "build", "latency", "graph", "round"])
    p.add_argument("--config")
    p.add_argument("--size", type=int, choices=[640, 1920], default=640)
    p.add_argument("--batch", type=int, choices=[4, 8], required=True)
    p.add_argument("--index", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--engine")
    p.add_argument("--build", type=int, default=0)
    p.add_argument("--round", default="")
    p.add_argument("--note", default="")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--capture-mode", default="global")
    p.add_argument("--graph-only", action="store_true")
    args = p.parse_args()
    {"onnx": make_onnx, "verify": verify, "build": build, "latency": latency_step, "graph": graph_step, "round": round_}[args.step](args)


if __name__ == "__main__":
    main()
