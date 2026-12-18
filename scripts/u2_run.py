"""U2: frames one after another. Throughput and per-frame latency of D-FINE-M at 1920x1088, from a decoded 1920x1080 uint8
RGB frame in RAM to boxes on the CPU, with U1's last step (one CUDA Graph with the fused pre-processing kernel) as the unit.

A slot is one copy of U1 step 7: its own TensorRT execution context on the shared engine, its own GPU buffers, pinned
staging and result buffers, stream, completion event and CUDA Graph (copy in, fused pre-processing, engine, postprocess,
copy out). Configurations (--config):

  ref    one slot, frame k+1 starts after frame k is on the CPU (U1 step 7, the single-stream base)
  buf2   one Python thread, 2 slots: while frame k runs on the GPU, frame k+1 is written into the next slot's pinned buffer
  buf3   and its graph is launched on that slot's stream, so its copy can overlap frame k's computation. Results are
         taken in frame order as soon as the oldest frame's event has completed (polled), then its slot is free again
  thr2   three threads, 2 or 3 slots: a producer writes frames into free slots, the main thread launches the graphs, a
  thr3   consumer waits for each frame's event in order (event.synchronize, which releases the GIL), copies the boxes and
         frees the slot

Modes: max (frames are always available: a frame is "ready" when a slot is free to take it; 1000 frames after a warmup of
200) and rate30, rate60, rate120 (frame i arrives at t0 + i / rate, like a camera, for 10 s; it is "ready" at its arrival
time; if no slot is free when it arrives, it is missed and counted). Latency of a frame: from ready to its boxes on the
CPU (copied out of the slot). FPS: frames done / (last done - first ready). 3 repeats of every mode. NVML samples (every
100 ms) give GPU utilization, power and the clock.

  measure  one engine and configuration in a new process: warmup, then max, rate30, rate60, rate120, 3 times in turn.
           Rows: results/U2.jsonl, per-frame times in results/timings/U2_*.csv
  check    build 1 of a precision: every configuration runs the 200 frames once (max mode); its outputs, in frame order,
           against b0 of U1 (D2's rule) and byte for byte against U1 step 7 (u1_fused.GraphFused). results/U2_check.jsonl
  round    under one GPU lock held by the caller: for build 1, 2, 3, both precisions and every configuration, measure
"""

import argparse
import csv
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

import u1_run
from common import RESULTS_DIR, ROOT, now, repo_commit
from u1_run import FRAME_H, FRAME_W, HEIGHT, LOCK_MHZ, WIDTH

EXPERIMENT = "U2"
CONFIGS = {"ref": ("single", 1), "buf2": ("single", 2), "buf3": ("single", 3), "thr2": ("threads", 2), "thr3": ("threads", 3)}
MODES = ("max", "rate30", "rate60", "rate120")
RATE_SECONDS = 10


class Shared:
    """Engine, fused pre-processing kernel and its constant tables, shared by the slots."""

    def __init__(self, path):
        import cupy
        import tensorrt as trt

        from u1_fused import SOURCE

        with open(path, "rb") as f:
            self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(f.read())
        rows, weights = u1_run.pil_bilinear_coeffs(FRAME_H, HEIGHT)
        self.rows = torch.from_numpy(rows).cuda().contiguous()
        self.weights = torch.from_numpy(weights).to(torch.int32).cuda().contiguous()
        self.lut = (torch.arange(256, dtype=torch.uint8).float() / 255.0).cuda()
        self.size = torch.tensor([[FRAME_W, FRAME_H]]).cuda()
        self.cupy = cupy
        self.kernel = cupy.RawKernel(SOURCE, "pre")


class Slot:
    THREADS = 256

    def __init__(self, shared):
        cp = shared.cupy
        self.s = shared
        self.ctx = shared.engine.create_execution_context()
        self.x = torch.empty((1, 3, HEIGHT, WIDTH), dtype=torch.float32, device="cuda")
        self.ctx.set_input_shape("images", tuple(self.x.shape))
        self.ctx.set_tensor_address("images", self.x.data_ptr())
        self.out = {}
        for n in u1_run.OUTPUTS:
            self.out[n] = torch.empty(tuple(self.ctx.get_tensor_shape(n)), dtype=torch.float32, device="cuda")
            self.ctx.set_tensor_address(n, self.out[n].data_ptr())
        self.u8 = torch.empty((FRAME_H, FRAME_W, 3), dtype=torch.uint8).pin_memory()
        self.u8_np = self.u8.numpy()
        self.u8_gpu = torch.empty((FRAME_H, FRAME_W, 3), dtype=torch.uint8, device="cuda")
        self.final = [torch.empty((1, 300), dtype=torch.int64).pin_memory(), torch.empty((1, 300, 4)).pin_memory(),
                      torch.empty((1, 300)).pin_memory()]
        self.args = (cp.asarray(self.u8_gpu), cp.asarray(shared.rows), cp.asarray(shared.weights), cp.asarray(shared.lut),
                     cp.asarray(self.x), cp.int32(HEIGHT), cp.int32(FRAME_W), cp.int32(shared.rows.shape[1]))
        self.stream = torch.cuda.Stream()
        self.done = torch.cuda.Event()
        self.work()  # one eager run before the capture
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.work(capturing=True)
        torch.cuda.synchronize()

    def work(self, capturing=False):
        from pipeline import postprocess

        cp = self.s.cupy
        with torch.cuda.stream(self.stream):
            self.u8_gpu.copy_(self.u8, non_blocking=True)
            grid = ((FRAME_W + self.THREADS - 1) // self.THREADS, HEIGHT)
            self.s.kernel(grid, (self.THREADS,), self.args, stream=cp.cuda.ExternalStream(self.stream.cuda_stream))
            if not self.ctx.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
            result = postprocess(self.out["pred_logits"], self.out["pred_boxes"], self.s.size)
            for h, t in zip(self.final, result):
                h.copy_(t, non_blocking=True)

    def load(self, frame):
        np.copyto(self.u8_np, frame)

    def submit(self):
        with torch.cuda.stream(self.stream):
            self.graph.replay()
            self.done.record(self.stream)

    def take(self):
        """The boxes of the finished frame, copied out of the slot (labels, xyxy boxes, scores of 300 queries)."""
        return [t[0].clone() for t in self.final]


def run_single(slots, frames, n, rate, keep=False):
    """One thread. Returns per-frame (ready, done), the outputs if keep, and the missed frame count."""
    free, pending = deque(slots), deque()
    ready, done, outs, missed = {}, {}, {}, 0
    t0, i = time.perf_counter(), 0
    while i < n or pending:
        now_ = time.perf_counter()
        if pending and pending[0][0].done.query():
            slot, k = pending.popleft()
            res = slot.take()
            done[k] = time.perf_counter()
            if keep:
                outs[k] = res
            free.append(slot)
            continue
        if i < n:
            arrival = t0 + i / rate if rate else now_
            if now_ >= arrival:
                if free:
                    slot = free.popleft()
                    ready[i] = arrival if rate else now_
                    slot.load(frames[i % len(frames)])
                    slot.submit()
                    pending.append((slot, i))
                    i += 1
                    continue
                if rate:  # the frame has arrived and every slot is busy: it is missed
                    missed += 1
                    i += 1
                    continue
            elif not pending and arrival - now_ > 0.002:
                time.sleep(arrival - now_ - 0.001)
    return ready, done, outs, missed


def run_threads(slots, frames, n, rate, keep=False):
    """Producer, launcher (this thread) and consumer."""
    free, submitq, doneq = queue.Queue(), queue.Queue(), queue.Queue()
    for s in slots:
        free.put(s)
    ready, done, outs, missed = {}, {}, {}, [0]
    t0 = time.perf_counter()

    def producer():
        for i in range(n):
            if rate:
                arrival = t0 + i / rate
                wait = arrival - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                try:
                    slot = free.get_nowait()
                except queue.Empty:
                    missed[0] += 1
                    continue
                ready[i] = arrival
            else:
                slot = free.get()
                ready[i] = time.perf_counter()
            slot.load(frames[i % len(frames)])
            submitq.put((slot, i))
        submitq.put(None)

    def consumer():
        while (item := doneq.get()) is not None:
            slot, k = item
            slot.done.synchronize()
            res = slot.take()
            done[k] = time.perf_counter()
            if keep:
                outs[k] = res
            free.put(slot)

    threads = [threading.Thread(target=producer), threading.Thread(target=consumer)]
    for t in threads:
        t.start()
    while (item := submitq.get()) is not None:
        item[0].submit()
        doneq.put(item)
    doneq.put(None)
    for t in threads:
        t.join()
    return ready, done, outs, missed[0]


RUNNERS = {"single": run_single, "threads": run_threads}


def make_slots(engine, config):
    shared = Shared(engine)
    kind, count = CONFIGS[config]
    return [Slot(shared) for _ in range(count)], RUNNERS[kind]


def build_info(engine):
    return u1_run.build_info(engine)


def measure(args):
    import latency
    from gpu_clock import TOLERANCE_MHZ, Sampler, check_lock

    idle = latency.gpu_state()
    if idle and int(idle["util_pct"]) > 10:
        raise SystemExit("GPU is busy")
    locked, evidence = check_lock(LOCK_MHZ)
    if not locked:
        raise SystemExit(f"GPU clock is not locked: {evidence}")
    build_run_id, precision = build_info(args.engine)
    frames = u1_run.load_frames()
    with torch.inference_mode():
        slots, runner = make_slots(args.engine, args.config)
        runner(slots, frames, args.warmup, None)
        tmp = tempfile.TemporaryDirectory()
        sampler = Sampler(Path(tmp.name) / "gpu.csv")
        done_runs = []
        for r in range(1, args.repeats + 1):
            for mode in args.modes:
                rate = None if mode == "max" else int(mode[4:])
                n = args.iters if rate is None else rate * RATE_SECONDS
                s0, t0 = latency.nvml_state(), time.perf_counter()
                ready, done, _, missed = runner(slots, frames, n, rate)
                done_runs.append((mode, r, n, ready, done, missed, s0, latency.nvml_state(), t0, time.perf_counter()))
                print(mode, r, "frames", len(done), "missed", missed, flush=True)
    samples = sampler.rows()
    if args.no_write:
        for mode, r, n, ready, done, missed, *_ in done_runs:
            lat = np.array([(done[k] - ready[k]) * 1000 for k in sorted(done)])
            fps = len(done) / (max(done.values()) - min(ready.values()))
            print(mode, r, "fps", round(fps, 1), "median", round(float(np.median(lat)), 3), "p99",
                  round(float(np.percentile(lat, 99)), 3), "missed", missed)
        return
    stamp = now().strftime("%Y%m%d-%H%M%S")
    base = {"experiment": EXPERIMENT, "repo_commit": repo_commit(), "config": args.config, "slots": CONFIGS[args.config][1],
            "threads": CONFIGS[args.config][0], "precision": precision, "engine": args.engine, "build_run_id": build_run_id,
            "build": args.build, "round": args.round, "unit": "U1 step 7 (one CUDA Graph with the fused pre-processing kernel)",
            "input": f"{FRAME_W}x{FRAME_H} uint8 RGB frame -> {WIDTH}x{HEIGHT} engine input", "batch": 1, "warmup": args.warmup,
            "frames_file": str(u1_run.FRAMES.relative_to(ROOT)), "clock_mode": "locked", "lock_gr_mhz": LOCK_MHZ,
            "lock_check": {k: v for k, v in evidence.items() if k != "limits"}, "tensorrt": __import__("tensorrt").__version__,
            "torch": torch.__version__, "status": "valid", "note": args.note}
    with open(RESULTS_DIR / f"{EXPERIMENT}.jsonl", "a") as f:
        for mode, r, n, ready, done, missed, s0, s1, t0, t1 in done_runs:
            keys = sorted(done)
            lat = np.array([(done[k] - ready[k]) * 1000 for k in keys])
            first, last = min(ready.values()), max(done.values())
            inside = [x for x in samples if t0 <= x["t"] <= t1]
            busy = [x for x in samples if first <= x["t"] <= last]
            row = {"date": now().isoformat(timespec="seconds"), "run_id": f"U2_{args.config}_{precision}_b{args.build}_{stamp}_{mode}_r{r}",
                   **base, "mode": mode, "rate_fps": None if mode == "max" else int(mode[4:]), "repeat": r, "frames_offered": n,
                   "frames_done": len(done), "frames_missed": missed, "fps": len(done) / (last - first),
                   "lat_median_ms": float(np.median(lat)), "lat_p95_ms": float(np.percentile(lat, 95)),
                   "lat_p99_ms": float(np.percentile(lat, 99)), "lat_mean_ms": float(lat.mean()), "lat_max_ms": float(lat.max()),
                   "gpu_util_mean_pct": float(np.mean([x["util_pct"] for x in busy])) if busy else None,
                   "power_mean_w": float(np.mean([x["power_w"] for x in busy])) if busy else None,
                   "gpu_samples": len(busy), "repeat_start": s0, "repeat_end": s1, "clock_samples": len(inside),
                   "clock_samples_off_lock": sum(abs(x["gr_mhz"] - LOCK_MHZ) > TOLERANCE_MHZ for x in inside)}
            path = RESULTS_DIR / "timings" / f"{row['run_id']}.csv"
            path.parent.mkdir(exist_ok=True)
            with open(path, "w", newline="") as c:
                w = csv.writer(c)
                w.writerow(["frame", "ready_s", "done_s", "ms"])
                w.writerows([k, f"{ready[k] - t0:.6f}", f"{done[k] - t0:.6f}", f"{(done[k] - ready[k]) * 1000:.6f}"] for k in keys)
            f.write(json.dumps(row) + "\n")
            print(row["run_id"], "fps", round(row["fps"], 1), "median", round(row["lat_median_ms"], 3), "p99", round(row["lat_p99_ms"], 3),
                  "missed", missed, "util", row["gpu_util_mean_pct"], "W", row["power_mean_w"], "off-lock", row["clock_samples_off_lock"], flush=True)


def check(args):
    """Outputs of every configuration, in frame order, against b0 (D2's rule) and U1 step 7 (bytes)."""
    from u1_fused import GraphFused

    frames = u1_run.load_frames()
    engine = u1_run.engines(args.precision)[0]
    build_run_id, precision = build_info(engine)
    with torch.inference_mode():
        b0 = u1_run.B0(engine)
        ref_b0 = [u1_run.detections(b0(f)) for f in frames]
        del b0
        u1 = GraphFused(engine)
        ref_u1 = [u1_run.detections(u1(f)) for f in frames]
        del u1
        torch.cuda.empty_cache()
        rows = []
        for config in args.configs:
            slots, runner = make_slots(engine, config)
            _, _, outs, missed = runner(slots, frames, len(frames), None, keep=True)
            got = [tuple(outs[k]) for k in range(len(frames))]
            same = sum(all(torch.equal(a, b) for a, b in zip(x, y)) for x, y in zip(ref_u1, got))
            rows.append({"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "experiment": EXPERIMENT,
                         "precision": precision, "engine": engine, "build_run_id": build_run_id, "config": config,
                         "frames": len(frames), "frames_returned": len(outs), "missed": missed,
                         "byte_identical_to_u1_step7": same,
                         "rule": "detection with score >= 0.5 found again: same class, IoU >= 0.9, score within 0.05",
                         **{f"{k}_vs_b0": v for k, v in u1_run.compare(ref_b0, got).items()}, "status": "valid"})
            print(config, {k: v for k, v in rows[-1].items() if k.startswith(("frames", "byte", "detections", "found", "new"))}, flush=True)
            del slots
            torch.cuda.empty_cache()
    with open(RESULTS_DIR / f"{EXPERIMENT}_check.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def round_(args):
    rid = now().strftime("%Y%m%d-%H%M%S")
    plan = {p: u1_run.engines(p) for p in ("fp16", "int8")}
    for p, es in plan.items():
        if len(es) != 3:
            raise SystemExit(f"{p}: {len(es)} builds, 3 needed")
    for i in range(3):
        for p in ("fp16", "int8"):
            for config in args.configs:
                cmd = [sys.executable, "scripts/u2_run.py", "measure", "--config", config, "--engine", plan[p][i],
                       "--build", str(i + 1), "--round", rid, "--note", f"U2 round {rid}"]
                print(now().strftime("%H:%M:%S"), " ".join(cmd[1:]), flush=True)
                subprocess.run(cmd, cwd=ROOT, check=True, env=os.environ | {"PYTHONNOUSERSITE": "1"})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["measure", "check", "round"])
    p.add_argument("--config", choices=CONFIGS)
    p.add_argument("--configs", nargs="+", default=list(CONFIGS))
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    p.add_argument("--engine")
    p.add_argument("--precision", choices=["fp16", "int8"])
    p.add_argument("--build", type=int, default=0)
    p.add_argument("--round", default="")
    p.add_argument("--note", default="")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--no-write", action="store_true", help="measure only: print, write nothing (for a trial run)")
    args = p.parse_args()
    {"measure": measure, "check": check, "round": round_}[args.cmd](args)


if __name__ == "__main__":
    main()
