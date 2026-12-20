"""EK step 2: speed of FP16, INT8 D2 final and fp8-fp16 at fixed batch 4 and 8, 640x640 and 1920x1088 (D2's batch method).

D2's method (scripts/d2_batch.py): the batch N model has the same precision of every node and the same Q/DQ scales as the batch 1 model,
the engine is built with a fixed batch N at the locked clock, latency is latency.py --batch N (model-only, time per batch). Here the
time per frame is the batch time divided by N, with and without a CUDA Graph.

  onnx     batch N model of a configuration (fp16 | int8 | fp8): FP32 export at batch N, ModelOpt placement with the node list of the batch 1
           model, scales of the batch 1 model written in; stops if anything differs from batch 1 (d2_batch.differences)
  build    one build (--index 1 to 3), rows results/EK.jsonl
  round    one session in turn over builds 1 to 3 of every member of a size and batch: latency.py --batch N, then the graph measurement
  640 FP16 and INT8 D2 final reuse D2's batch engines (results/D2_batch.jsonl); the other models and engines are made here.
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


def fp32(size, batch):
    if size == 640:
        if not d2_batch.fp32_path(batch).exists():
            d2_batch.export(batch)
        return d2_batch.fp32_path(batch)
    path = OUT / f"dfine-m_{HI}_f1920_fp32_b{batch}.onnx"
    if not path.exists():
        import f1920c_run

        OUT.mkdir(parents=True, exist_ok=True)
        f1920c_run.export_onnx(path, batch)
    return path


def calib_images(size, batch):
    from PIL import Image

    from selection import pick

    if size == 1920:
        from d2b_run import preprocess
    else:
        from pipeline import preprocess
    xs = []
    for n in pick("train2017", batch, 0):
        with Image.open(COCO_DIR / "train2017" / n) as img:
            xs.append(preprocess(img)[None].numpy())
    return {"images": np.concatenate(xs)}


def reader(size, batch):
    from onnxruntime.quantization.calibrate import CalibrationDataReader

    class OneBatch(CalibrationDataReader):
        def __init__(self):
            super().__init__()
            self.served = False

        def get_first(self):
            return calib_images(size, batch)

        def get_next(self):
            if self.served:
                return None
            self.served = True
            return calib_images(size, batch)

        def rewind(self):
            self.served = False

    return OneBatch()


def make_fp16(size, batch):
    import onnx
    from modelopt.onnx.autocast.convert import convert_to_f16

    d1 = json.loads((RESULTS_DIR / "autocast_D1.json").read_text())
    names = [n["node"] for n in d1["fp32_nodes"]]
    return convert_to_f16(onnx.load(str(fp32(size, batch))), keep_io_types=True, nodes_to_exclude=[f"^{re.escape(n)}$" for n in names]), {"fp32_nodes": len(names)}


def make_quantized(config, size, batch):
    """INT8 D2 final (entropy scales) or fp8-fp16 (FP8 scales) at batch N: placement on the batch N export, scales copied from batch 1."""
    import onnx
    from onnx import numpy_helper

    mq = import_module("modelopt.onnx.quantization.quantize")
    if config == "int8":
        rec = json.loads((RESULTS_DIR / (f"D2_kademeli_quantize_{D2_FINAL}.json" if size == 640 else f"F1920c_quantize_f1920-{HI}-{D2_FINAL}.json")).read_text())
        full = json.loads((RESULTS_DIR / ("D2_quantize_entropy-n500.json" if size == 640 else f"F1920c_quantize_f1920-{HI}-entropy-n500.json")).read_text())
        kept, selected, mode, extra = set(rec["nodes_selected_names"]), set(full["nodes_selected_names"]), "int8", {}
    else:
        rec = json.loads((RESULTS_DIR / ("FP8_mix_fp8-fp16.json" if size == 640 else f"FP8_mix_f1920-{HI}-fp8-fp16.json")).read_text())
        full = json.loads((RESULTS_DIR / ("FP8_quantize_max-n500.json" if size == 640 else f"FP8_quantize_f1920-{HI}-max-n500.json")).read_text())
        kept, selected, mode = set(rec["fp8_node_names"]), set(full["nodes_selected_names"]), "fp8"
    out_of = sorted(selected - kept)
    with tempfile.TemporaryDirectory(prefix="ek_batch_") as tmp:
        source, made = shutil.copyfile(fp32(size, batch), Path(tmp) / "in.onnx"), Path(tmp) / "out.onnx"
        kw = {"quantize_mode": "fp8"} if mode == "fp8" else {}
        mq.quantize(str(source), calibration_method="max", calibration_data_reader=reader(size, batch), output_path=str(made),
                    nodes_to_exclude=[f"^{re.escape(n)}$" for n in out_of], **kw)
        model = onnx.load(str(made))
    refp = refs(config, size)
    ref = onnx.load(str(refp))
    scales = d2_batch.qdq(ref)[0]
    init = {t.name: t for t in model.graph.initializer}
    quantized = {n.output[0]: n.input[0] for n in model.graph.node if n.op_type == "QuantizeLinear"}
    weight = d2_batch.is_weight(model)
    copied = 0
    for n in model.graph.node:
        t = n.input[0] if n.op_type == "QuantizeLinear" else quantized.get(n.input[0]) if n.op_type == "DequantizeLinear" else None
        if t in scales and not weight(t):
            init[n.input[1]].CopyFrom(numpy_helper.from_array(scales[t], n.input[1]))
            copied += 1
    return model, {"nodes_left_out": len(out_of), "scale_initializers_copied": copied}


def make_onnx(args):
    import onnx

    OUT.mkdir(parents=True, exist_ok=True)
    config, size, batch = args.config, args.size, args.batch
    model, extra = make_fp16(size, batch) if config == "fp16" else make_quantized(config, size, batch)
    refp = refs(config, size)
    diff = d2_batch.differences(model, onnx.load(str(refp)), batch)
    bad = {k: diff[k] for k in ("activation_scales_differ", "weight_scales_differ", "q_and_dq_scale_unequal", "quantized_inputs_differ", "precision_differs") if diff[k]}
    if bad:
        raise SystemExit(f"the batch {batch} model does not match batch 1: {json.dumps(bad)[:2000]}")
    path = OUT / f"dfine-m_{config}-{size}_b{batch}.onnx"
    onnx.save(model, str(path))
    onnx.checker.check_model(str(path))
    rec = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "config": config, "size": size, "batch": batch,
           "output": os.path.relpath(path, ROOT), "output_sha256": sha(path), "batch1_model": os.path.relpath(refp, ROOT), "batch1_model_sha256": sha(refp),
           "fp32_export": os.path.relpath(fp32(size, batch), ROOT), **extra, "against_batch1": diff}
    record_path(config, size, batch).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(diff, indent=1)[:2500])


def rows():
    path = RESULTS_DIR / f"{EXP}.jsonl"
    return [json.loads(x) for x in open(path)] if path.exists() else []


def engine(config, size, batch, index):
    if size == 640 and config in ("fp16", "int8"):
        return d2_batch.engine("fp16_autocast" if config == "fp16" else D2_INT8_TAG, batch, index)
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
    return 1920 if HI in Path(engine_path).name else 640


def latency_step(args):
    import latency as shared
    from d2_engine import with_calib_method

    info = json.loads((ROOT / args.engine).with_suffix(".json").read_text())
    with_calib_method(shared, info.get("calib_method"))
    if size_of(args.engine) == 1920:
        import d4_run

        d4_run.use_1920_preprocess(shared)
    sys.argv = ["latency.py", "--backend", "tensorrt", "--engine", args.engine, "--experiment", EXP, "--precision", info["precision"], "--tf32", "on",
                "--batch", str(args.batch), "--clock-mode", "locked", "--lock-mhz", str(LOCK), "--note", args.note]
    shared.main()


def graph_step(args):
    """d4b_run.graph with inputs of N images per call, as latency.py --batch N builds them (64 tensors, image i to i + N - 1)."""
    import d4b_run

    def inputs(size):
        import torch
        from PIL import Image

        import latency

        if size == 1920:
            import d4_run

            d4_run.use_1920_preprocess(latency)
        files = sorted((COCO_DIR / "val2017").glob("*.jpg"))[:64]
        pil = [Image.open(f).convert("RGB") for f in files]
        return [torch.stack([latency.preprocess(pil[(i + j) % len(pil)]) for j in range(args.batch)]).cuda() for i in range(len(pil))]

    d4b_run.EXPERIMENT = EXP
    d4b_run.inputs = inputs
    d4b_run.graph(args)


def py(*cmd):
    print(now().strftime("%H:%M:%S"), " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(PY), *map(str, cmd)], cwd=ROOT, check=True, env=os.environ | {"PYTHONNOUSERSITE": "1"})


def round_(args):
    plan = [(c, [engine(c, args.size, args.batch, i) for i in (1, 2, 3)]) for c in ("fp16", "int8", "fp8")]
    rid = now().strftime("%Y%m%d-%H%M%S")
    note = f"EK batch round {rid}, size {args.size}, batch {args.batch}, engines measured in turn, latency.py then graph."
    for i in range(3):
        for c, es in plan:
            name = f"{c}-{args.size}-bs{args.batch}"
            py("scripts/ek_batch.py", "latency", "--engine", es[i], "--batch", args.batch, "--note", f"{name}, build {i + 1}. {note}")
            py("scripts/ek_batch.py", "graph", "--engine", es[i], "--batch", args.batch, "--config", name, "--build", i + 1, "--round", rid)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["onnx", "build", "latency", "graph", "round"])
    p.add_argument("--config", choices=["fp16", "int8", "fp8"])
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
    args = p.parse_args()
    {"onnx": make_onnx, "build": build, "latency": latency_step, "graph": graph_step, "round": round_}[args.step](args)


if __name__ == "__main__":
    main()
