"""FP8 phase: D-FINE-M with FP8 (E4M3), INT8 and FP16 mixed Q/DQ models in TensorRT 11.5, next to FP16 and INT8 D2 final.

Configurations (scripts/fp8_mix.py has the node sets):
  fp8-full         backbone, encoder and decoder FP8, attention MatMuls FP8, box coordinate arithmetic FP16
  fp8-full-coord   the same with the coordinate arithmetic FP8 too
  fp8-fp16         encoder and decoder FP8, backbone and attention MatMuls FP16
  fp8-int8         backbone FP8, encoder and decoder INT8 (D2 final's nodes and scales), attention MatMuls FP8
  fp8-int8-fp16    backbone FP16, encoder and decoder INT8 (D2 final), attention MatMuls FP8

Steps (one process each, GPU steps are run by the caller under scripts/gpu_run.sh):
  quantize  FP8 base model of the FP32 ONNX file (fp8_quantize.py, max calibration, 500 images); --size 1920 uses the
            adapted FP32 model of F1920c and its 1920x1088 pre-processing
  mix       the five Q/DQ models from the FP8 and the INT8 base (fp8_mix.py)
  build     one TensorRT build (--index 1 to 3) with build_trt.build at the locked clock, rows in results/FP8.jsonl
  eval      full val2017 mAP of a build (build 1; --final allows builds 2 and 3)
  ort       full val2017 mAP of the Q/DQ model in ONNX Runtime (d2_diag.py), results/FP8_ort.jsonl
  layers    precision of every engine layer, and for every Q/DQ node whether its engine layer runs in that precision
  latency-engine, graph, check, round  as D2yan: latency.py (protocol), model-only with and without a CUDA Graph, outputs
            of both on the same inputs, and one session in turn over builds 1 to 3 of every member
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import common
from common import LAYERS_DIR, RESULTS_DIR, ROOT, now

EXPERIMENT = "FP8"
HI = "1920x1088"
PY = Path(sys.executable)  # the main environment, which started this process
CONFIGS = ("fp8-full", "fp8-full-coord", "fp8-fp16", "fp8-int8", "fp8-int8-fp16")
EXTRA = ("fp8-bb", "fp8-attn")  # diagnosis configurations, one build each, accuracy only
PRECISION = {"fp8-bb": "fp8", "fp8-attn": "fp8", "fp8-full": "fp8", "fp8-full-coord": "fp8", "fp8-fp16": "fp8", "fp8-int8": "mixed", "fp8-int8-fp16": "mixed"}
D2_FINAL = "encoder-decoder-noattn-nocoord-entropy-n500"
LOCK_MHZ = 2505

# size -> (FP32 ONNX, source record of its sha256, INT8 base record, D2 final record, FP8 base tag)
SIZES = {
    640: {"fp32": "engines/dfine-m_fp32.onnx", "source_record": None, "fp8_tag": "max-n500",
          "int8_base": "D2_quantize_entropy-n500.json", "int8_final": f"D2_kademeli_quantize_{D2_FINAL}.json"},
    1920: {"fp32": "engines/F1920c/dfine-m_1920x1088_f1920_fp32.onnx", "source_record": "results/F1920c_export.json",
           "fp8_tag": f"f1920-{HI}-max-n500",
           "int8_base": "F1920c_quantize_f1920-1920x1088-entropy-n500.json",
           "int8_final": f"F1920c_quantize_f1920-1920x1088-{D2_FINAL}.json"},
}


def variant(config, size):
    return config if size == 640 else f"f1920-{HI}-{config}"


def rows(name=f"{EXPERIMENT}.jsonl"):
    path = RESULTS_DIR / name
    return [json.loads(x) for x in open(path)] if path.exists() else []


def py(*cmd):
    print(now().strftime("%H:%M:%S"), " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(PY), *map(str, cmd)], cwd=ROOT, check=True, env=os.environ | {"PYTHONNOUSERSITE": "1"})


def quantize(args):
    s = SIZES[args.size]
    cmd = ["scripts/fp8_quantize.py", "--onnx", s["fp32"], "--tag", s["fp8_tag"], "--method", "max", "--images", "500",
           "--size", str(args.size)]
    if s["source_record"]:
        cmd += ["--source-record", s["source_record"]]
    py(*cmd)


def mix(args):
    s = SIZES[args.size]
    for config in (args.config and [args.config]) or CONFIGS:
        py("scripts/fp8_mix.py", config, "--fp8-record", f"FP8_quantize_{s['fp8_tag']}.json", "--int8-record", s["int8_base"],
           "--int8-final-record", s["int8_final"], "--name", variant(config, args.size))


def build(args):
    import build_trt
    import d2_engine

    config = args.config
    name = variant(config, args.size)
    record = json.loads((RESULTS_DIR / f"{EXPERIMENT}_mix_{name}.json").read_text())
    onnx_path = record["output"]
    if hashlib.sha256((ROOT / onnx_path).read_bytes()).hexdigest() != record["output_sha256"]:
        raise SystemExit(f"{onnx_path} is not the model of its record")
    precision = PRECISION[config]
    method = record["calib_method_fp8"] if precision == "fp8" else None
    seen = []
    d2_engine.with_calib_method(build_trt, method, seen)
    kinds = f"{record['fp8_nodes']} FP8 nodes" + (f" and {record['int8_nodes']} INT8 nodes" if record["int8_nodes"] else "")
    build_trt.build(argparse.Namespace(
        onnx=onnx_path, experiment=EXPERIMENT, model="dfine-m", precision=precision, tf32="on", variant=name, builds=3,
        quant_method="modelopt-onnx-ptq-fp8" if precision == "fp8" else "modelopt-onnx-ptq-fp8+int8", calib_images=500,
        profile_iters=0, clock_mode="locked", lock_mhz=LOCK_MHZ,
        note=(f"configuration {config}, input {'1920x1088' if args.size == 1920 else '640x640'}: {kinds}, quantization record "
              f"results/{EXPERIMENT}_mix_{name}.json, its output sha256 {record['output_sha256']}. FP8 calibration {record['calib_method_fp8']}, "
              f"INT8 calibration {record['calib_method_int8']}, 500 images; strongly typed network from the ONNX types, builder "
              f"optimization level 3 (default).")), args.index)
    sidecar = ROOT / "engines" / f"{seen[0]}.json"
    sidecar.write_text(json.dumps(json.loads(sidecar.read_text()) | {"calib_method": method, "config": config}, indent=1) + "\n")


def builds(config, size, precision=None):
    """Engine paths of builds 1 to 3, newest valid locked build of each index."""
    precision = precision or PRECISION[config]
    out = {}
    for r in rows():
        m = re.search(rf"_{precision}_tf32-on-{re.escape(variant(config, size))}-b(\d)_trt-build_", r["run_id"])
        if m and r["status"] == "valid" and r["clock_mode"] == "locked":
            out[int(m.group(1))] = f"engines/{r['run_id']}.engine"
    return [out[i] for i in sorted(out)]


def evaluate(args):
    import d4_run

    d4_run.EXPERIMENT = EXPERIMENT
    d4_run.eval_engine(args)


def ort(args):
    import d2_diag
    import eval_coco

    name = variant(args.config, args.size)
    record = json.loads((RESULTS_DIR / f"{EXPERIMENT}_mix_{name}.json").read_text())
    if args.size == 1920:
        import d4_run

        d4_run.use_1920_preprocess(eval_coco)
    sys.argv = ["d2_diag.py", record["output"], "--backend", "ort", "--label", f"onnxruntime {name}",
                "--out", str(RESULTS_DIR / f"{EXPERIMENT}_ort.jsonl")]
    d2_diag.main()


def profile(args):
    """Per-layer times (IProfiler, 200 runs, locked clock) summed per block and precision, results/FP8_profile.jsonl."""
    from d2_kademeli import profile_engines

    profile_engines(args.engines, 200, out=f"{EXPERIMENT}_profile.jsonl")


def latency_engine(args):
    import d4_run

    d4_run.EXPERIMENT = EXPERIMENT
    d4_run.latency_engine(args)


def graph(args):
    import d4b_run

    d4b_run.EXPERIMENT = EXPERIMENT
    d4b_run.graph(args)


def check(args):
    import d4b_run

    d4b_run.EXPERIMENT = EXPERIMENT
    d4b_run.check(args)


def reference_builds(kind, size):
    """Builds 1 to 3 of a reference: FP16 (AutoCast) or INT8 D2 final. 640: the D1/D1b and D2 engines of every earlier
    round; 1920: the F1920c engines (adapted weights, as the FP8 engines of this phase)."""
    import d4_run

    if size == 640:
        return d4_run.group("fp16" if kind == "fp16" else "d2final")
    path = RESULTS_DIR / "F1920c.jsonl"
    precision, pat = ("fp16", "-autocast") if kind == "fp16" else ("int8", f"-{D2_FINAL}")
    out = {}
    for line in open(path):
        r = json.loads(line)
        m = re.search(rf"_{precision}_tf32-on-.*{re.escape(pat)}-b(\d)_trt-build_", r["run_id"])
        if m and "-bs2-" not in r["run_id"] and r["status"] == "valid" and r["clock_mode"] == "locked" and HI in r["run_id"] and "f1920" in r["run_id"]:
            out[int(m.group(1))] = f"engines/{r['run_id']}.engine"
    return [out[i] for i in sorted(out)]


def members(size, configs=CONFIGS):
    out = [(f"fp16-{size}", reference_builds("fp16", size)), (f"int8-d2final-{size}", reference_builds("int8", size))]
    out += [(f"{c}-{size}", builds(c, size)) for c in configs if builds(c, size)]
    return out


def round_(args):
    plan = members(args.size, args.configs or CONFIGS)
    for name, es in plan:
        if len(es) != 3:
            raise SystemExit(f"{name}: {len(es)} builds, 3 needed")
    rid = now().strftime("%Y%m%d-%H%M%S")
    note = f"FP8 round {rid}, size {args.size}, engines measured in turn, latency.py then graph."
    for i in range(3):
        for name, es in plan:
            py("scripts/fp8_run.py", "latency-engine", "--engine", es[i], "--note", f"{name}, build {i + 1}. {note}")
            py("scripts/fp8_run.py", "graph", "--engine", es[i], "--config", name, "--build", str(i + 1), "--round", rid,
               "--capture-mode", args.capture_mode)


def main():
    steps = {"quantize": quantize, "mix": mix, "build": build, "eval": evaluate, "ort": ort, "latency-engine": latency_engine,
             "graph": graph, "check": check, "round": round_, "profile": profile}
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=steps)
    p.add_argument("--config", default="")
    p.add_argument("--configs", nargs="*", default=[])
    p.add_argument("--size", type=int, choices=[640, 1920], default=640)
    p.add_argument("--index", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--engine")
    p.add_argument("--engines", nargs="*", default=[])
    p.add_argument("--build", type=int, default=0)
    p.add_argument("--round", default="")
    p.add_argument("--note", default="")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--capture-mode", choices=["global", "thread_local", "relaxed"], default="global")
    args = p.parse_args()
    if args.step in ("build", "ort") and args.config not in CONFIGS + EXTRA:
        p.error(f"--config is one of {CONFIGS + EXTRA}")
    steps[args.step](args)


if __name__ == "__main__":
    main()
