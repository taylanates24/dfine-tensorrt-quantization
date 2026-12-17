"""D5: the GPU sequence of the plan (scripts/d5_plan.py), step by step, each under the project-wide GPU lock.

  python scripts/d5_gpu.py [--dry-run]      (main environment, from this worktree; not itself under the lock)

Every step takes the lock for itself and gives it back, so other agents' GPU jobs (D2-yan) queue between steps:
  gpu  scripts/gpu_run.sh: waits for the lock
  cpu  scripts/d5_locked.sh: a heavy CPU job, started only when the lock is free, holding it until it ends
A latency round is one step: the configurations of one size on one build index, in turn, under one lock; the order turns
round every round (Taylan's decision of 2026-12-17). The lock is given back between rounds.

Completed steps are appended to data/d5a_yolo/logs/d5_gpu_done.txt and skipped when the script runs again. The script
stops at the first step that fails; status 3 is a stop of the mAP rules (d5_attncheck.py map). ONNX Runtime evaluations
use the CUDA provider and run as GPU steps (Taylan's second decision of 2026-12-17).
Order: day block, then the Ultralytics block (CPU calibration first), as in the plan.
"""

import argparse
import shlex
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from common import ROOT

PY = "/home/taylan/projects/dfine-tensorrt-quantization/.condaenv/bin/python"
DONE = ROOT / "data" / "d5a_yolo" / "logs" / "d5_gpu_done.txt"
SIZES = ("640", "1920")


def run5(step, config, size, extra=""):
    return f"{PY} scripts/d5_run.py {step} --config {config} --size {size} {extra}".strip()


def derived(recipe):
    c = f"int8-{recipe}-attnfp16"
    return [(f"derive-{recipe}", "cpu", [f"{PY} scripts/d5_derive.py --variant {recipe}"]),
            (f"build-{c}-640", "gpu", [run5("build", c, "640")]),
            (f"attn-{c}-640", "gpu", [run5("attn", c, "640")]),
            (f"eval-{c}-640", "gpu", [run5("eval", c, "640")]),
            (f"ort-{c}-640", "gpu", [run5("ort", c, "640")])]


def gates(recipe):
    """ONNX Runtime mAP of the recipe's main INT8 model, then the mAP rules of both of its INT8 configurations. After the
    FP16 evaluation, which the second rule needs."""
    c = f"int8-{recipe}"
    return [(f"ort-{c}-640", "gpu", [run5("ort", c, "640")])] + [
        (f"mapgate-{x}", "cpu", [f"{PY} scripts/d5_run.py mapgate --config {x} --size 640"]) for x in (f"{c}-attnfp16", c)]


def engines(configs):
    out = []
    for size in SIZES:
        for c in configs:
            out += [(f"build-{c}-{size}", "gpu", [run5("build", c, size)]), (f"attn-{c}-{size}", "gpu", [run5("attn", c, size)])]
    out += [(f"eval-{c}-640", "gpu", [run5("eval", c, "640")]) for c in configs]
    return out


def rounds(configs, tag=""):
    out = []
    for size in SIZES:
        for i in (1, 2, 3):
            order = configs if i % 2 else configs[::-1]
            # latency.py stops while utilization from the job before is still above 10%: 15 s before each run, as graph_ab.sh
            out.append((f"latency{tag}-{size}-b{i}", "gpu", [f"sleep 15 && {run5('latency', c, size, f'--index {i}')}" for c in order]))
    return out


def steps():
    day = [(f"quantize-entropy-{s}", "gpu", [f"{PY} scripts/d5_quantize.py --variant entropy --size {s}"]) for s in SIZES]
    day += derived("entropy")
    day += engines(["fp32", "fp16", "int8-entropy"])
    day += gates("entropy")
    day += rounds(["fp32", "fp16", "int8-entropy"])
    night = [(f"quantize-ultralytics-{s}", "cpu", [f"env CUDA_VISIBLE_DEVICES= {PY} scripts/d5_quantize.py --variant ultralytics --size {s}"])
             for s in SIZES]
    night += derived("ultralytics")
    night += engines(["int8-ultralytics"])
    night += gates("ultralytics")
    # FP16 again in the same session as Ultralytics' INT8 (Taylan's decision of 2026-12-17)
    night += rounds(["fp16", "int8-ultralytics"], "-night")
    return day + night


def now():
    return datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M:%S")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    done = set(DONE.read_text().split()) if DONE.exists() else set()
    for name, kind, cmds in steps():
        if name in done:
            print(f"[{now()}] skip {name} (done)", flush=True)
            continue
        wrapper = "scripts/gpu_run.sh" if kind == "gpu" else "scripts/d5_locked.sh"
        body = " && ".join(cmds)
        cmd = [wrapper, "bash", "-c", "set -euo pipefail; " + body]
        print(f"[{now()}] start {name}: {wrapper} {shlex.quote(body)}", flush=True)
        if args.dry_run:
            continue
        code = subprocess.run(cmd, cwd=ROOT).returncode
        print(f"[{now()}] end {name}: exit {code}", flush=True)
        if code:
            sys.exit(code)
        with open(DONE, "a") as f:
            f.write(name + "\n")
    print(f"[{now()}] all steps done", flush=True)


if __name__ == "__main__":
    main()
