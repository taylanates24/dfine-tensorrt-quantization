"""NV: run results/NV_mha_issue/nv_mha_repro.py over the boundary conditions, each condition in a new Python process with
3 builds (new builder and empty timing cache per build). Rows go to results/NV_mha_runs.jsonl with a run label.

    scripts/gpu_run.sh python scripts/nv_matrix.py --label trt11 [--python .condaenv-trt10/bin/python]

The caller holds the GPU lock; the children do not take it again.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "results/NV_mha_issue/nv_mha_repro.py"
OUT = ROOT / "results/NV_mha_runs.jsonl"

BASE = {"tokens": 400, "heads": 8, "head-dim": 32, "batch": 1, "qdq": "all", "opt-level": 3, "seed": 0,
        "value-source": "proj", "key-source": "input"}
CONDITIONS = [
    ("base", {}),
    ("seed 1", {"seed": 1}),
    ("seed 2", {"seed": 2}),
    ("tokens 100", {"tokens": 100}),
    ("tokens 2040", {"tokens": 2040}),
    ("heads 4", {"heads": 4}),
    ("heads 16", {"heads": 16}),
    ("head dim 16", {"head-dim": 16}),
    ("head dim 64", {"head-dim": 64}),
    ("batch 4", {"batch": 4}),
    ("level 5", {"opt-level": 5}),
    ("level 5, tokens 2040", {"opt-level": 5, "tokens": 2040}),
    ("Q/DQ attn (value projection FP16)", {"qdq": "attn"}),
    ("Q/DQ vproj (attention FP16)", {"qdq": "vproj"}),
    ("Q/DQ qk only", {"qdq": "qk"}),
    ("Q/DQ noattn (attention MatMul inputs FP16)", {"qdq": "noattn"}),
    ("no Q/DQ (FP16)", {"qdq": "none"}),
    ("V network input", {"value-source": "input"}),
    ("V network input, no Q/DQ (FP16)", {"value-source": "input", "qdq": "none"}),
    ("K Transpose of network input", {"key-source": "input_t"}),
    ("K Transpose of network input, no Q/DQ (FP16)", {"key-source": "input_t", "qdq": "none"}),
    ("K projection", {"key-source": "proj"}),
    ("K projection, no Q/DQ (FP16)", {"key-source": "proj", "qdq": "none"}),
    ("V and K network inputs, no Q/DQ (FP16), tokens 2040", {"value-source": "input", "qdq": "none", "tokens": 2040}),
    ("no Q/DQ (FP16), tokens 2040", {"qdq": "none", "tokens": 2040}),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--only", nargs="+", default=[], help="condition names to run, default all")
    p.add_argument("--builds", type=int, default=3)
    args = p.parse_args()
    for name, change in CONDITIONS:
        if args.only and name not in args.only:
            continue
        opts = BASE | change
        tmp = OUT.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        cmd = [args.python, "-I", str(SCRIPT), "--builds", str(args.builds), "--json", str(tmp),
               *[x for k, v in opts.items() for x in (f"--{k}", str(v))]]
        r = subprocess.run(cmd, cwd=SCRIPT.parent, capture_output=True, text=True)
        print(f"== {name}\n{r.stdout.strip()}", flush=True)
        if r.returncode:
            print(r.stderr[-3000:], flush=True)
            row = {"label": args.label, "condition": name, "options": opts, "status": "failed", "stderr": r.stderr[-3000:]}
        else:
            row = {"label": args.label, "condition": name, "options": opts, "status": "valid", **json.loads(tmp.read_text().splitlines()[-1])}
            tmp.unlink()
        with open(OUT, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
