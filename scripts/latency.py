"""Latency for any backend, following docs/protocol.md.

Model-only: a CUDA input tensor is ready, time covers the backend call.
End-to-end: a decoded image is in RAM (PIL for D-FINE, a BGR array for YOLO26), time covers pre-processing, upload,
the backend call, post-processing and the copy of the results to the CPU. JPEG decoding is not included.
Each repeat is written as its own results row, with the GPU clock, temperature and power at its start
and end in the note.

GPU memory: the cudaMemGetInfo difference defined in docs/protocol.md. The first reading is taken with
the input tensors already on the GPU and before the backend is loaded, the second right after the timed
model-only inferences of each repeat. Every repeat's value is written, but only repeat 1 is reported.

Extra records, which do not change the measurement:
  results/timings/<run_id>.csv      time of every timed inference, model-only and end-to-end
  results/timings/<run_id>_gpu.csv  GPU clock, temperature and power every 100 ms, from a separate process
--no-record turns both off. It exists only for scripts/recording_check.py.

--clock-mode locked needs --lock-mhz, the value the lock was set to. The script stops without measuring if the
clock is not held at that value, see scripts/gpu_clock.py.
"""

import argparse
import csv
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from common import COCO_DIR, RESULTS_DIR, append_result, base_row, gpu_state, make_run_id, nvml_state
from gpu_clock import FIELDS as GPU_FIELDS
from gpu_clock import TOLERANCE_MHZ, Sampler, check_lock, limits
# preprocess and postprocess: D-FINE's steps, looked up in this module when called (model_functions)
from pipeline import (
    add_backend_args, backend_note, engine_fields, make_backend, model_functions, model_spec, postprocess, preprocess,
    run_kind,
)


def cuda_used_mb():
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


def timed(fn, inputs, warmup, iters):
    """Synchronized wall time of fn over the inputs, in ms, and the start time of each timed call."""
    out, start = np.empty(iters), np.empty(iters)
    for i in range(warmup + iters):
        x = inputs[i % len(inputs)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(x)
        torch.cuda.synchronize()
        if i >= warmup:
            out[i - warmup] = (time.perf_counter() - t0) * 1000
            start[i - warmup] = t0
    return out, start


def write_timings(run_id, phases, t_zero):
    path = RESULTS_DIR / "timings" / f"{run_id}.csv"
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["phase", "i", "start_s", "ms"])
        for phase, (ms, start) in phases.items():
            w.writerows([phase, i, f"{s - t_zero:.6f}", f"{v:.6f}"] for i, (v, s) in enumerate(zip(ms, start)))


def write_gpu(run_id, samples, phases, t_zero, t_end):
    """Samples of one repeat. Each is marked with the timed phase it falls in, or 'warmup'."""
    windows = {p: (start[0], start[-1] + ms[-1] / 1000) for p, (ms, start) in phases.items()}
    with open(RESULTS_DIR / "timings" / f"{run_id}_gpu.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["phase", "time_s", *GPU_FIELDS[1:]])
        for r in samples:
            if t_zero <= r["t"] <= t_end:
                phase = next((p for p, (a, b) in windows.items() if a <= r["t"] <= b), "warmup")
                w.writerow([phase, f"{r['t'] - t_zero:.3f}", *(f"{r[k]:g}" for k in GPU_FIELDS[1:-1]), f"{r['read_ms']:.3f}"])


def main():
    p = argparse.ArgumentParser()
    add_backend_args(p)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--images", type=int, default=64, help="distinct val images to cycle through")
    p.add_argument("--clock-mode", choices=["default", "locked"], required=True)
    p.add_argument("--lock-mhz", type=int, help="expected GPU core clock, for --clock-mode locked")
    p.add_argument("--lock-mem-mhz", type=int, help="expected memory clock, only if it is really locked")
    p.add_argument("--no-record", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if (args.clock_mode == "locked") != (args.lock_mhz is not None):
        raise SystemExit("--lock-mhz is required for --clock-mode locked, and only for it")
    if args.iters < 1000 or args.repeats < 3:
        raise SystemExit("protocol needs at least 1000 timed inferences and 3 repeats")

    idle = gpu_state()
    print("GPU before start:", idle)
    if idle and int(idle["util_pct"]) > 10:
        raise SystemExit("GPU is busy")

    build = engine_fields(args)
    lock_note = ""
    if args.clock_mode == "locked":
        locked, evidence = check_lock(args.lock_mhz, args.lock_mem_mhz)
        print("lock check:", evidence)
        if not locked:
            raise SystemExit("GPU clock is not locked at the expected value, nothing was measured")
        lock_note = f"lock check {evidence}, "

    load, prepare, decode = model_functions(model_spec(args.model), sys.modules[__name__])
    files = sorted((COCO_DIR / "val2017").glob("*.jpg"))[: args.images]
    pil = [load(f) for f in files]  # decoded images: PIL for D-FINE, BGR arrays for YOLO26
    batches = [[pil[(i + j) % len(pil)] for j in range(args.batch)] for i in range(len(pil))]
    tensors = [torch.stack([prepare(x)[0] for x in b]).cuda() for b in batches]
    tmp = tempfile.TemporaryDirectory()
    sampler = None if args.no_record else Sampler(Path(tmp.name) / "gpu.csv")
    mem_before = cuda_used_mb()
    backend = make_backend(args)

    def e2e(batch):
        x, metas = zip(*(prepare(img) for img in batch))
        # both uploads before the backend call, as before: an upload after it would wait for the engine to finish
        x, metas = torch.stack(x).cuda(), torch.stack(metas).cuda()
        return [t.cpu() for t in decode(backend(x), metas)]

    group = make_run_id(args.experiment, args.model, args.precision, run_kind(args, "latency"))
    done = []
    with torch.inference_mode():
        for r in range(1, args.repeats + 1):
            lim = limits()
            start, t_zero = nvml_state(), time.perf_counter()
            m = timed(backend, tensors, args.warmup, args.iters)
            mem = cuda_used_mb() - mem_before
            e = timed(e2e, batches, args.warmup, args.iters)
            end, t_end = nvml_state(), time.perf_counter()
            phases = {"model": m, "e2e": e}
            row = base_row()
            row.update(
                **build, run_id=f"{group}_r{r}", experiment=args.experiment, model=args.model,
                precision=args.precision, tf32=args.tf32, clock_mode=args.clock_mode,
                lock_gr_mhz=args.lock_mhz, lock_mem_mhz=args.lock_mem_mhz, batch=args.batch,
                lat_model_median_ms=float(np.median(m[0])), lat_model_p95_ms=float(np.percentile(m[0], 95)),
                lat_e2e_median_ms=float(np.median(e[0])), lat_e2e_p95_ms=float(np.percentile(e[0], 95)),
                throughput=1000 * args.batch / float(np.mean(m[0])),
                gpu_mem_mb=mem, gpu_mem_method="cudaMemGetInfo_delta",
                note=(
                    f"repeat {r}/{args.repeats}, warmup {args.warmup}, iters {args.iters}, "
                    f"{len(pil)} val images, throughput from mean model-only time, {lock_note}"
                    f"clock limits before the repeat {lim}, "
                    f"GPU before start {idle}, repeat start {start}, repeat end {end}. {backend_note(args)}{args.note}"
                ).strip(),
            )
            done.append((row, phases, t_zero, t_end))
            print(row["run_id"], {k: round(v, 3) for k, v in row.items() if k.startswith("lat_")}, flush=True)

    # Files are written after the last repeat, so writing cannot disturb a measurement.
    samples = sampler.rows() if sampler else []
    for row, phases, t_zero, t_end in done:
        if sampler:
            write_timings(row["run_id"], phases, t_zero)
            write_gpu(row["run_id"], samples, phases, t_zero, t_end)
            if args.clock_mode == "locked":
                inside = [s for s in samples if t_zero <= s["t"] <= t_end]
                off = sum(abs(s["gr_mhz"] - args.lock_mhz) > TOLERANCE_MHZ for s in inside)
                row["note"] += f" Clock samples off the locked value during the repeat: {off} of {len(inside)}."
                print(row["run_id"], f"off-lock samples: {off}/{len(inside)}")
        append_result(row, args.out or RESULTS_DIR / f"{args.experiment}.jsonl")


if __name__ == "__main__":
    main()
