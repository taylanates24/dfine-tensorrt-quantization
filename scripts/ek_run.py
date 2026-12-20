"""Extra measurements (EK): driver. Reuses the FP8 phase's steps with experiment name EK (rows in results/EK.jsonl, EK_graph.jsonl).

Step 1: speed of F1920c's diagnosis variant "pan-decoder" (INT8 only in the second half of the encoder and in the decoder, the first
half of the encoder in FP16; mAP 0.5124 at 1920x1088 in results/F1920c_diag.jsonl) against F1920c's FP16 and INT8 D2 final and the
FP8 phase's fp8-fp16 at 1920x1088, D2yan's method.

  build-diag    one build (--index 1 to 3) of the diagnosis ONNX file of F1920c, entropy-calibrated Q/DQ model, locked clock
  latency-engine, graph, check   as fp8_run.py, rows with experiment EK
  round         one session in turn over builds 1 to 3 of every member (--set diag1920)
"""

import argparse
import hashlib
import json
import sys

import fp8_run
from common import RESULTS_DIR, ROOT

EXP = "EK"
fp8_run.EXPERIMENT = EXP
DIAG_TAG = f"f1920-{fp8_run.HI}-diag-pan-decoder"
DIAG_RECORD = f"F1920c_diag_quantize_{DIAG_TAG}.json"


def diag_builds():
    out = {}
    for r in fp8_run.rows(f"{EXP}.jsonl"):
        import re
        m = re.search(rf"_int8_tf32-on-{re.escape(DIAG_TAG)}-b(\d)_trt-build_", r["run_id"])
        if m and r["status"] == "valid" and r["clock_mode"] == "locked":
            out[int(m.group(1))] = f"engines/{r['run_id']}.engine"
    return [out[i] for i in sorted(out)]


def build_diag(args):
    import build_trt
    import d2_engine

    rec = json.loads((RESULTS_DIR / DIAG_RECORD).read_text())
    if hashlib.sha256((ROOT / rec["output"]).read_bytes()).hexdigest() != rec["output_sha256"]:
        raise SystemExit("the diagnosis model changed")
    seen = []
    d2_engine.with_calib_method(build_trt, "entropy", seen)
    build_trt.build(argparse.Namespace(
        onnx=rec["output"], experiment=EXP, model="dfine-m", precision="int8", tf32="on", variant=DIAG_TAG, builds=3,
        quant_method="modelopt-onnx-ptq", calib_images=500, profile_iters=0, clock_mode="locked", lock_mhz=fp8_run.LOCK_MHZ,
        note=(f"F1920 weights, diagnosis variant pan-decoder of F1920c (D2 final without Q/DQ on the backbone, the attention MatMuls, the box arithmetic "
              f"and the first half of the encoder), {rec['nodes_selected']} quantized nodes, record results/{DIAG_RECORD}, output sha256 "
              f"{rec['output_sha256']}. Entropy calibration, 500 images.")), args.index)
    side = ROOT / "engines" / f"{seen[0]}.json"
    side.write_text(json.dumps(json.loads(side.read_text()) | {"calib_method": "entropy"}, indent=1) + "\n")


def members(name):
    if name == "diag1920":
        return [("fp16-1920", fp8_run.reference_builds("fp16", 1920)), ("int8-d2final-1920", fp8_run.reference_builds("int8", 1920)),
                ("fp8-fp16-1920", fp8_run.builds("fp8-fp16", 1920)), ("diag-pan-decoder-1920", diag_builds())]
    raise SystemExit(f"unknown set {name}")


def round_(args):
    plan = members(args.set)
    for name, es in plan:
        if len(es) != 3:
            raise SystemExit(f"{name}: {len(es)} builds, 3 needed")
    rid = fp8_run.now().strftime("%Y%m%d-%H%M%S")
    note = f"EK round {rid}, set {args.set}, engines measured in turn, latency.py then graph."
    for i in range(3):
        for name, es in plan:
            fp8_run.py("scripts/ek_run.py", "latency-engine", "--engine", es[i], "--note", f"{name}, build {i + 1}. {note}")
            fp8_run.py("scripts/ek_run.py", "graph", "--engine", es[i], "--config", name, "--build", str(i + 1), "--round", rid,
                       "--capture-mode", args.capture_mode)


def main():
    steps = {"build-diag": build_diag, "latency-engine": fp8_run.latency_engine, "graph": fp8_run.graph, "check": fp8_run.check, "round": round_}
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=steps)
    p.add_argument("--set", default="diag1920")
    p.add_argument("--index", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--engine")
    p.add_argument("--engines", nargs="*", default=[])
    p.add_argument("--config", default="")
    p.add_argument("--build", type=int, default=0)
    p.add_argument("--round", default="")
    p.add_argument("--note", default="")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--capture-mode", choices=["global", "thread_local", "relaxed"], default="global")
    args = p.parse_args()
    steps[args.step](args)


if __name__ == "__main__":
    main()
