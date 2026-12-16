"""Diagnostic for a clock lock: which of the core and memory clocks is held, and does it survive heavy load?

Phases, in this order: idle, small matrix products with pauses (light), PyTorch D-FINE-M at batch 16, and large FP32
matrix products as a synthetic upper bound on power. A locked clock has the same value in every phase.
--no-cuda-seconds adds a phase before all others, without a CUDA context. CUDA itself raises the memory clock, so only
this phase can show that the memory clock is free to move.
"""

import argparse
import csv
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from common import RESULTS_DIR, base_row, gpu_state, now
from gpu_clock import FIELDS, Sampler, limits
from pipeline import add_backend_args, make_backend


def main():
    p = argparse.ArgumentParser()
    add_backend_args(p)
    p.add_argument("--seconds", type=float, default=120, help="length of each heavy phase")
    p.add_argument("--light-seconds", type=float, default=45, help="length of the idle and light phases")
    p.add_argument("--no-cuda-seconds", type=float, default=0)
    args = p.parse_args()
    if int(gpu_state()["util_pct"]) > 10:
        raise SystemExit("GPU is busy")
    tmp = tempfile.TemporaryDirectory()
    before = []
    if args.no_cuda_seconds:
        sampler = Sampler(Path(tmp.name) / "gpu.csv")
        time.sleep(args.no_cuda_seconds)
        before = sampler.rows()
    model = make_backend(args)
    small = torch.rand(256, 256, device="cuda")
    images, mat = torch.rand(16, 3, 640, 640, device="cuda"), torch.rand(8192, 8192, device="cuda")
    loads = {
        "idle": (lambda: time.sleep(0.1), args.light_seconds),
        "light": (lambda: (small @ small, time.sleep(0.005)), args.light_seconds),
        "dfine_torch_batch16": (lambda: model(images), args.seconds),
        "matmul_fp32_8192": (lambda: mat @ mat, args.seconds),
    }
    out = {"date": now().isoformat(timespec="seconds"), "repo_commit": base_row()["repo_commit"],
           "limits": limits(), "loads": {}}
    if before:
        out["no_cuda"] = {"seconds": args.no_cuda_seconds, "samples": len(before)} | {
            f"{k}_seen": sorted({int(r[k]) for r in before}) for k in ("gr_mhz", "mem_mhz")}
        print("no_cuda", out["no_cuda"], flush=True)
    for name, (fn, seconds) in loads.items():
        sampler = Sampler(Path(tmp.name) / "gpu.csv")
        t0 = time.perf_counter()
        with torch.inference_mode():
            while time.perf_counter() - t0 < seconds:
                fn()
                if name != "idle":
                    torch.cuda.synchronize()
        rows = [r for r in sampler.rows() if t0 <= r["t"]]
        path = RESULTS_DIR / "timings" / f"clock_probe_{args.experiment}_{name}.csv"
        path.parent.mkdir(exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_s", *FIELDS[1:]])
            w.writerows([f"{r['t'] - t0:.3f}", *(f"{r[k]:g}" for k in FIELDS[1:])] for r in rows)
        stat = lambda k: [float(np.percentile([r[k] for r in rows], q)) for q in (0, 50, 100)]
        out["loads"][name] = {"seconds": seconds, "samples": len(rows)}
        out["loads"][name] |= {f"{k}_min_median_max": stat(k) for k in ("gr_mhz", "mem_mhz", "power_w", "temp_c")}
        out["loads"][name]["event_reasons_seen"] = sorted({int(r["event_reasons"]) for r in rows})
        print(name, out["loads"][name], flush=True)
    (RESULTS_DIR / f"clock_probe_{args.experiment}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
