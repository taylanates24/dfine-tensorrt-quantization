"""Does the extra recording in latency.py change the measured times?

Runs blocks of model-only batch 1 inferences in one process, alternating recording on and off, so slow drift hits
both sides equally. "On" means the 100 ms sampler process is running. The order inside each pair alternates.
Diagnostic only, results go to results/recording_check_<experiment>_<kind>.json.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import COCO_DIR, RESULTS_DIR, base_row, gpu_state, now
from gpu_clock import Sampler
from latency import timed
from pipeline import add_backend_args, engine_fields, make_backend, preprocess, run_kind


def main():
    p = argparse.ArgumentParser()
    add_backend_args(p)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=200)
    args = p.parse_args()
    engine_fields(args)
    idle = gpu_state()
    if idle and int(idle["util_pct"]) > 10:
        raise SystemExit("GPU is busy")

    files = sorted((COCO_DIR / "val2017").glob("*.jpg"))[:64]
    tensors = [preprocess(Image.open(f))[None].cuda() for f in files]
    backend = make_backend(args)
    tmp = tempfile.TemporaryDirectory()
    blocks, reads = [], []
    with torch.inference_mode():
        timed(backend, tensors, 0, 1000)
        for k in range(args.pairs):
            for on in ((True, False) if k % 2 == 0 else (False, True)):
                sampler = Sampler(Path(tmp.name) / "gpu.csv") if on else None
                ms, _ = timed(backend, tensors, args.warmup, args.iters)
                rows = sampler.rows() if sampler else []
                reads += [r["read_ms"] for r in rows]
                blocks.append({"pair": k, "recording": on, "median_ms": float(np.median(ms)),
                               "p95_ms": float(np.percentile(ms, 95)), "samples": len(rows)})
                print(blocks[-1], flush=True)

    side = lambda on, key: [b[key] for b in sorted(blocks, key=lambda b: b["pair"]) if b["recording"] is on]
    diff = np.subtract(side(True, "median_ms"), side(False, "median_ms"))
    env = base_row()
    result = {
        "date": now().isoformat(timespec="seconds"), "kind": run_kind(args, "recording-check"),
        "repo_commit": env["repo_commit"], "pairs": args.pairs, "iters_per_block": args.iters,
        "median_of_block_medians_on_ms": float(np.median(side(True, "median_ms"))),
        "median_of_block_medians_off_ms": float(np.median(side(False, "median_ms"))),
        "paired_diff_on_minus_off_ms": {"median": float(np.median(diff)), "min": float(diff.min()), "max": float(diff.max())},
        "off_block_spread_ms": [min(side(False, "median_ms")), max(side(False, "median_ms"))],
        "nvml_read_ms_median": float(np.median(reads)),
        "blocks": blocks,
    }
    path = RESULTS_DIR / f"recording_check_{args.experiment}_{run_kind(args, 'x')[:-2]}.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    print(path, json.dumps({k: v for k, v in result.items() if k != "blocks"}, indent=1))


if __name__ == "__main__":
    main()
