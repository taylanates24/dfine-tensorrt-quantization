# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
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

  python scripts/d5_gpu.py --phase d5b [--dry-run]
D5b (Taylan, 2026-12-18): the INT8 models with the head's score path in float (d5b_derive.py), both recipes and sizes,
3 builds each, the attention check (reported only), 640x640 mAP in TensorRT and ONNX Runtime with D5's mAP stop rules,
the check of a wider Ultralytics exclusion pattern (d5b_pattern.py), then latency rounds of the best variant by its 640x640
TensorRT mAP with FP16 in the same rounds. The rounds are added once both evaluations exist: run the script again.
""" 

import argparse
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from common import ROOT

PY = str(Path.home() / "projects/dfine-tensorrt-quantization/.condaenv/bin/python")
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


D5B = [f"int8-{r}+score-fp16" for r in ("entropy", "ultralytics")]


def best_d5b():
    """The D5b variant with the higher 640x640 TensorRT mAP (build 1), or None while one is missing."""
    import json

    maps = {}
    for line in (ROOT / "results" / "D5.jsonl").read_text().splitlines():
        r = json.loads(line)
        for c in D5B:
            if f"-640x640-{c}-b1_trt-eval_" in r["run_id"] and r.get("status") == "valid":
                maps[c] = r["map50_95"]
    return max(maps, key=maps.get) if len(maps) == len(D5B) else None


def steps_d5b():
    out = [("d5b-derive", "cpu", [f"{PY} scripts/d5b_derive.py"]),
           ("d5b-pattern", "cpu", [f"env CUDA_VISIBLE_DEVICES= {PY} scripts/d5b_pattern.py"])]
    for size in SIZES:
        for c in D5B:
            out += [(f"build-{c}-{size}", "gpu", [run5("build", c, size)]), (f"attn-{c}-{size}", "gpu", [run5("attn", c, size)])]
    for c in D5B:
        out += [(f"eval-{c}-640", "gpu", [run5("eval", c, "640")]), (f"ort-{c}-640", "gpu", [run5("ort", c, "640")]),
                (f"mapgate-{c}", "cpu", [f"{PY} scripts/d5_run.py mapgate --config {c} --size 640"])]
    best = best_d5b()
    if best:
        out += rounds(["fp16", best], "-d5b")
    else:
        out.append(("d5b-best-pending", "stop", []))
    return out


D5C_BASE = "int8-ultralytics+score-fp16"
D5C_MAIN = ["backbone", "c2psa", "neck", "head"]
D5C_PARTS = {"backbone": ["b-p2", "b-p3", "b-p4", "b-p5"], "neck": ["n-td4", "n-td3", "n-bu4", "n-bu5"],
             "head": ["h-box", "h-cls"], "c2psa": ["c-attn", "c-rest"]}
D5C_LATENCY_GAIN = 0.003  # Taylan: latency only for variants that win back at least 0.3 points against the base


def maps640():
    import json

    out = {}
    for line in (ROOT / "results" / "D5.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "-640x640-" in r["run_id"] and "-b1_trt-eval_" in r["run_id"] and r.get("status") == "valid":
            out[r["run_id"].split("-640x640-")[1].split("-b1_trt-eval_")[0]] = r["map50_95"]
    return out


def d5c_block(c):
    return c.removeprefix(D5C_BASE + "+").removesuffix("-fp16")


def steps_d5c():
    """Round 1: the four blocks. Round 2: the parts of the block that wins back most. Round 3: latency of the variants that
    win back at least 0.3 points, 3 builds at both sizes, with FP16 and the base in the same rounds. A later round is added
    once the mAPs of the earlier one exist: run the script again."""
    cfg = lambda b: f"{D5C_BASE}+{b}-fp16"

    def maps_of(blocks):
        out = []
        for b in blocks:
            out += [(f"build-{cfg(b)}-640", "gpu", [run5("build", cfg(b), "640")]), (f"eval-{cfg(b)}-640", "gpu", [run5("eval", cfg(b), "640")]),
                    (f"ort-{cfg(b)}-640", "gpu", [run5("ort", cfg(b), "640")]),
                    (f"mapgate-{cfg(b)}", "light", [f"{PY} scripts/d5_run.py mapgate --config {cfg(b)} --size 640"])]
        return out

    out = [("d5c-derive-main", "cpu", [f"{PY} scripts/d5c_derive.py --blocks {' '.join(D5C_MAIN)}"])] + maps_of(D5C_MAIN)
    m = maps640()
    if D5C_BASE not in m or any(cfg(b) not in m for b in D5C_MAIN):
        return out + [("d5c-round2-pending", "stop", [])]
    worst = max(D5C_MAIN, key=lambda b: m[cfg(b)])
    parts = D5C_PARTS[worst]
    out += [(f"d5c-derive-{worst}-parts", "light", [f"{PY} scripts/d5c_derive.py --blocks {' '.join(parts)}"])] + maps_of(parts)
    if any(cfg(b) not in m for b in parts):
        return out + [("d5c-round3-pending", "stop", [])]
    fast = [cfg(b) for b in D5C_MAIN + parts if m[cfg(b)] - m[D5C_BASE] >= D5C_LATENCY_GAIN]
    for c in fast:
        out += [(f"build3-{c}-{size}", "gpu", [run5("build", c, size, "--builds 3")]) for size in SIZES]
    if fast:
        out += rounds(["fp16", D5C_BASE, *fast], "-d5c")
    return out


def code_state(step, phase="d5b"):
    """Before each D5b step: HEAD and the sha256 of every file outside results/ that differs from it. Commits are not
    allowed on weekdays 04:00-19:00, so D5b's rows say -dirty; this ties each step to the exact code it ran."""
    import hashlib
    import json

    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    files = {}
    for line in git("status", "--porcelain", "-uall", "--", ".", ":!results").splitlines():
        path = ROOT / line[3:]
        files[line[3:]] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "deleted"
    row = {"date": datetime.now(ZoneInfo("Europe/Istanbul")).isoformat(timespec="seconds"), "step": step,
           "head": git("rev-parse", "HEAD").strip(), "uncommitted": files}
    with open(ROOT / "results" / f"D{phase[1:]}_code.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def now():
    return datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M:%S")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--phase", choices=["d5", "d5b", "d5c"], default="d5")
    args = p.parse_args()
    done = set(DONE.read_text().split()) if DONE.exists() else set()
    for name, kind, cmds in {"d5": steps, "d5b": steps_d5b, "d5c": steps_d5c}[args.phase]():
        if kind == "stop":
            print(f"[{now()}] {name}: the next round needs the mAPs of this one; run again", flush=True)
            return
        if name in done:
            print(f"[{now()}] skip {name} (done)", flush=True)
            continue
        # light: reads two result rows (the mAP rules), no lock needed
        wrapper = {"gpu": "scripts/gpu_run.sh", "cpu": "scripts/d5_locked.sh", "light": None}[kind]
        # under the lock, right before the step: free space on C: (Taylan's disk rule of 2026-12-18), exit 4 below 20 GB
        check = [f"scripts/disk_check.sh {shlex.quote(name)} results/D{args.phase[1:]}_disk.jsonl"] if kind != "light" else []
        body = " && ".join(check + cmds)
        cmd = ([wrapper] if wrapper else []) + ["bash", "-c", "set -euo pipefail; " + body]
        print(f"[{now()}] start {name}: {wrapper} {shlex.quote(body)}", flush=True)
        if args.dry_run:
            continue
        if args.phase in ("d5b", "d5c"):
            code_state(name, args.phase)
        code = subprocess.run(cmd, cwd=ROOT).returncode
        print(f"[{now()}] end {name}: exit {code}", flush=True)
        if code:
            sys.exit(code)
        with open(DONE, "a") as f:
            f.write(name + "\n")
    print(f"[{now()}] all steps done", flush=True)


if __name__ == "__main__":
    main()
