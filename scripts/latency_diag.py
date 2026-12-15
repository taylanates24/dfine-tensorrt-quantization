"""Diagnostic, not a protocol measurement: is PyTorch latency bound by the GPU or by the CPU?

For each batch size, records how long the CPU takes to submit the work (the call returns before the GPU
finishes, unless the model itself waits for it) and the total time after synchronization. If the total time
barely grows from batch 1 to batch 4, a fixed cost and not GPU computation sets the batch 1 latency.
"""

import argparse
import json
import time

import numpy as np
import pynvml as nv
import torch

from common import RESULTS_DIR, now
from pipeline import add_backend_args, make_backend


def main():
    p = argparse.ArgumentParser()
    add_backend_args(p)
    p.add_argument("--iters", type=int, default=500)
    args = p.parse_args()
    nv.nvmlInit()
    h = nv.nvmlDeviceGetHandleByIndex(0)
    backend = make_backend(args)
    out = []
    for batch in (1, 4, 8, 16):
        x = torch.rand(batch, 3, 640, 640, device="cuda")
        submit, total, clock, power = [], [], [], []
        with torch.inference_mode():
            for i in range(100 + args.iters):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                backend(x)
                t1 = time.perf_counter()
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                if i >= 100:
                    submit.append((t1 - t0) * 1000)
                    total.append((t2 - t0) * 1000)
                    if i % 50 == 0:
                        clock.append(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM))
                        power.append(nv.nvmlDeviceGetPowerUsage(h) / 1000)
        row = {
            "batch": batch,
            "submit_median_ms": float(np.median(submit)),
            "total_median_ms": float(np.median(total)),
            "total_ms_per_image": float(np.median(total)) / batch,
            "sm_clock_mhz_median": float(np.median(clock)),
            "power_w_median": float(np.median(power)),
        }
        out.append(row)
        print(row, flush=True)
    path = RESULTS_DIR / f"latency_diag_{args.experiment}.json"
    path.write_text(json.dumps({"date": now().isoformat(timespec="seconds"), "rows": out}, indent=2) + "\n")


if __name__ == "__main__":
    main()
