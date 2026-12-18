"""U3: end-to-end throughput and latency with two frames per graph (batch 2), against U2's batch 1 slots, D-FINE-M 1920x1088.

A slot holds B frames (B = the engine's batch): B pinned 1920x1080 uint8 frame buffers, U1's fused pre-processing kernel
launched once per frame into the engine's B x 3 x 1088 x 1920 input, the engine, pipeline.postprocess of the B frames
and the copy of their 300 labels, boxes and scores into pinned buffers, all in one CUDA Graph on the slot's stream (U2's
slot with B frames; B = 1 is U2's slot). One Python thread runs the loop of U2's single-thread configurations:

  - a frame that is ready goes into the open slot if it has room, else it opens a free slot (if none is free: in the
    camera modes the frame is missed, in max mode the loop waits for a slot)
  - the open slot is launched when it holds B frames, or (camera modes, batch 2) when its first frame has waited
    --wait-ms without a second one; it then runs with one frame and the result of its second input is thrown away
  - results are taken in launch order when the oldest slot's event has completed (polled), then the slot is free

Configurations: b1-ref, b1-buf3 (batch 1 engine, 1 and 3 slots: U2's ref and buf3), b2-ref, b2-buf2, b2-buf3 (batch 2
engine, 1, 2 and 3 slots of two frames).

Modes:
  max                       frames always available, 1000 frames after a warmup of 200 (a frame is ready when a slot
                            can take it). FPS = frames done / (last done - first ready)
  cam30-aligned, cam60-...  two cameras at 30 or 60 FPS each for 10 s. Camera A's frame i arrives at t0 + i / rate, camera
                            B's at the same time (aligned) or half a period later (offset). A frame is ready at arrival
  ...-offset-w2, -pair      batch 2 with offset cameras: wait at most 2 ms for the second frame (w2), or wait until a second
                            frame arrives, at most one period (pair). Aligned cameras use w2: the two frames come together
Camera A sends frames 0, 2, 4, ... of the U1 set, camera B frames 1, 3, 5, ... Latency: ready to boxes on the CPU.

  measure  one engine and configuration in a new process: warmup, then every mode of its batch, 3 times in turn
  check    build 1: all configurations on the 200 frames (max mode), each frame's boxes against U1's b0 and against the
           same frame in b1-ref, D2's rule; frame order checked
  round    under one GPU lock held by the caller: build 1, 2, 3, both precisions, every configuration
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

import u1_run
import u3_engines
from common import RESULTS_DIR, ROOT, now, repo_commit
from u1_run import FRAME_H, FRAME_W, HEIGHT, LOCK_MHZ, WIDTH
from u2_run import Shared

EXPERIMENT = "U3"
CONFIGS = {"b1-ref": (1, 1), "b1-buf3": (1, 3), "b2-ref": (2, 1), "b2-buf2": (2, 2), "b2-buf3": (2, 3)}
MODES = {1: ("max", "cam30-aligned", "cam60-aligned", "cam30-offset", "cam60-offset"),
         2: ("max", "cam30-aligned-w2", "cam60-aligned-w2", "cam30-offset-w2", "cam30-offset-pair", "cam60-offset-w2",
             "cam60-offset-pair")}
SECONDS = 10
WAIT_MS = 2.0


class Slot:
    THREADS = 256

    def __init__(self, shared, batch):
        cp = shared.cupy
        self.s, self.batch = shared, batch
        self.ctx = shared.engine.create_execution_context()
        self.x = torch.empty((batch, 3, HEIGHT, WIDTH), dtype=torch.float32, device="cuda")
        self.ctx.set_input_shape("images", tuple(self.x.shape))
        self.ctx.set_tensor_address("images", self.x.data_ptr())
        self.out = {}
        for n in u1_run.OUTPUTS:
            self.out[n] = torch.empty(tuple(self.ctx.get_tensor_shape(n)), dtype=torch.float32, device="cuda")
            self.ctx.set_tensor_address(n, self.out[n].data_ptr())
        self.u8 = torch.empty((batch, FRAME_H, FRAME_W, 3), dtype=torch.uint8).pin_memory()
        self.u8_np = self.u8.numpy()
        self.u8_gpu = torch.empty((batch, FRAME_H, FRAME_W, 3), dtype=torch.uint8, device="cuda")
        self.size = shared.size.repeat(batch, 1)
        self.final = [torch.empty((batch, 300), dtype=torch.int64).pin_memory(), torch.empty((batch, 300, 4)).pin_memory(),
                      torch.empty((batch, 300)).pin_memory()]
        self.args = [(cp.asarray(self.u8_gpu[b]), cp.asarray(shared.rows), cp.asarray(shared.weights), cp.asarray(shared.lut),
                      cp.asarray(self.x[b]), cp.int32(HEIGHT), cp.int32(FRAME_W), cp.int32(shared.rows.shape[1]))
                     for b in range(batch)]
        self.stream = torch.cuda.Stream()
        self.done = torch.cuda.Event()
        self.frames = []  # (frame id, ready time) of the frames in the slot
        self.work()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.work()
        torch.cuda.synchronize()

    def work(self):
        from pipeline import postprocess

        cp = self.s.cupy
        with torch.cuda.stream(self.stream):
            self.u8_gpu.copy_(self.u8, non_blocking=True)
            grid = ((FRAME_W + self.THREADS - 1) // self.THREADS, HEIGHT)
            ext = cp.cuda.ExternalStream(self.stream.cuda_stream)
            for args in self.args:
                self.s.kernel(grid, (self.THREADS,), args, stream=ext)
            if not self.ctx.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
            result = postprocess(self.out["pred_logits"], self.out["pred_boxes"], self.size)
            for h, t in zip(self.final, result):
                h.copy_(t, non_blocking=True)

    def add(self, frame, fid, ready):
        np.copyto(self.u8_np[len(self.frames)], frame)
        self.frames.append((fid, ready))

    def full(self):
        return len(self.frames) == self.batch

    def submit(self):
        with torch.cuda.stream(self.stream):
            self.graph.replay()
            self.done.record(self.stream)

    def take(self):
        """(frame id, ready, boxes) of the frames in the slot. The result of an unused second input is not taken."""
        out = [(fid, ready, [t[b].clone() for t in self.final]) for b, (fid, ready) in enumerate(self.frames)]
        self.frames = []
        return out


def schedule(mode, n_max):
    """[(offset s or None, frame id)] in arrival order. Camera A: ids 0, 2, 4, ..., camera B: 1, 3, 5, ..."""
    if mode == "max":
        return [(None, k) for k in range(n_max)]
    rate = int(mode[3:5])
    shift = 0.5 / rate if "offset" in mode else 0.0
    items = [(i / rate, 2 * i) for i in range(rate * SECONDS)] + [(i / rate + shift, 2 * i + 1) for i in range(rate * SECONDS)]
    return sorted(items)


def wait_s(mode, batch):
    if batch == 1 or mode == "max":
        return None
    if mode.endswith("-pair"):
        return 1.0 / int(mode[3:5])  # at most one period: the other camera's next frame is due by then
    return WAIT_MS / 1000


def run(slots, frames, sched, wait, keep=False):
    """The single-thread loop. Returns {id: ready}, {id: done}, {id: boxes} if keep, missed, launches with one frame."""
    free, pending = deque(slots), deque()
    ready, done, outs, missed, single = {}, {}, {}, 0, 0
    open_slot, opened = None, 0.0
    t0, i, n = time.perf_counter(), 0, len(sched)
    while i < n or pending or open_slot:
        now_ = time.perf_counter()
        if pending and pending[0].done.query():
            slot = pending.popleft()
            for fid, r, boxes in slot.take():
                done[fid] = time.perf_counter()
                if keep:
                    outs[fid] = boxes
            free.append(slot)
            continue
        if open_slot and (open_slot.full() or i >= n or (wait is not None and now_ - opened >= wait)):
            single += not open_slot.full()
            open_slot.submit()
            pending.append(open_slot)
            open_slot = None
            continue
        if i < n:
            offset, fid = sched[i]
            arrival = now_ if offset is None else t0 + offset
            if now_ >= arrival:
                if open_slot is None and free:
                    open_slot, opened = free.popleft(), arrival
                if open_slot is not None:
                    open_slot.add(frames[fid % len(frames)], fid, arrival)
                    ready[fid] = arrival
                    i += 1
                    continue
                if offset is not None:  # arrived, every slot busy: missed
                    missed += 1
                    i += 1
                    continue
            elif not pending and open_slot is None and arrival - now_ > 0.002:
                time.sleep(arrival - now_ - 0.001)
    return ready, done, outs, missed, single


def make_slots(engine, config):
    batch, count = CONFIGS[config]
    info = json.loads((ROOT / engine).with_suffix(".json").read_text())
    if info.get("batch", 1) != batch:
        raise SystemExit(f"{engine} has batch {info.get('batch', 1)}, {config} needs {batch}")
    shared = Shared(engine)
    return [Slot(shared, batch) for _ in range(count)]


def measure(args):
    import latency
    from gpu_clock import TOLERANCE_MHZ, Sampler, check_lock

    idle = latency.gpu_state()
    if idle and int(idle["util_pct"]) > 10:
        raise SystemExit("GPU is busy")
    locked, evidence = check_lock(LOCK_MHZ)
    if not locked:
        raise SystemExit(f"GPU clock is not locked: {evidence}")
    build_run_id, precision = u1_run.build_info(args.engine)
    batch = CONFIGS[args.config][0]
    frames = u1_run.load_frames()
    done_runs = []
    with torch.inference_mode():
        slots = make_slots(args.engine, args.config)
        run(slots, frames, schedule("max", args.warmup), None)
        tmp = tempfile.TemporaryDirectory()
        sampler = Sampler(Path(tmp.name) / "gpu.csv")
        for r in range(1, args.repeats + 1):
            for mode in MODES[batch]:
                s0, t0 = latency.nvml_state(), time.perf_counter()
                res = run(slots, frames, schedule(mode, args.iters), wait_s(mode, batch))
                done_runs.append((mode, r, *res, s0, latency.nvml_state(), t0, time.perf_counter()))
                print(mode, r, "done", len(res[1]), "missed", res[3], "single", res[4], flush=True)
    samples = sampler.rows()
    if args.no_write:
        for mode, r, ready, done, _, missed, single, *_ in done_runs:
            lat = np.array([(done[k] - ready[k]) * 1000 for k in sorted(done)])
            print(mode, r, "fps", round(len(done) / (max(done.values()) - min(ready.values())), 1), "median",
                  round(float(np.median(lat)), 3), "p99", round(float(np.percentile(lat, 99)), 3), "missed", missed, "single", single)
        return
    stamp = now().strftime("%Y%m%d-%H%M%S")
    base = {"experiment": EXPERIMENT, "repo_commit": repo_commit(), "config": args.config, "batch": batch,
            "slots": CONFIGS[args.config][1], "precision": precision, "engine": args.engine, "build_run_id": build_run_id,
            "build": args.build, "round": args.round, "wait_ms_rule": WAIT_MS, "warmup": args.warmup,
            "input": f"{FRAME_W}x{FRAME_H} uint8 RGB frames -> {WIDTH}x{HEIGHT} engine input",
            "frames_file": str(u1_run.FRAMES.relative_to(ROOT)), "clock_mode": "locked", "lock_gr_mhz": LOCK_MHZ,
            "lock_check": {k: v for k, v in evidence.items() if k != "limits"}, "tensorrt": __import__("tensorrt").__version__,
            "torch": torch.__version__, "status": "valid", "note": args.note}
    with open(RESULTS_DIR / f"{EXPERIMENT}_e2e.jsonl", "a") as f:
        for mode, r, ready, done, _, missed, single, s0, s1, t0, t1 in done_runs:
            keys = sorted(done)
            lat = np.array([(done[k] - ready[k]) * 1000 for k in keys])
            first, last = min(ready.values()), max(done.values())
            inside = [x for x in samples if t0 <= x["t"] <= t1]
            busy = [x for x in samples if first <= x["t"] <= last]
            wait = wait_s(mode, batch)
            row = {"date": now().isoformat(timespec="seconds"), "run_id": f"U3_{args.config}_{precision}_b{args.build}_{stamp}_{mode}_r{r}",
                   **base, "mode": mode, "wait_ms": None if wait is None else wait * 1000, "repeat": r,
                   "frames_offered": len(ready) + missed, "frames_done": len(done), "frames_missed": missed,
                   "launches_with_one_frame": single, "fps": len(done) / (last - first),
                   "lat_median_ms": float(np.median(lat)), "lat_p95_ms": float(np.percentile(lat, 95)),
                   "lat_p99_ms": float(np.percentile(lat, 99)), "lat_mean_ms": float(lat.mean()), "lat_max_ms": float(lat.max()),
                   "gpu_util_mean_pct": float(np.mean([x["util_pct"] for x in busy])) if busy else None,
                   "power_mean_w": float(np.mean([x["power_w"] for x in busy])) if busy else None, "gpu_samples": len(busy),
                   "repeat_start": s0, "repeat_end": s1, "clock_samples": len(inside),
                   "clock_samples_off_lock": sum(abs(x["gr_mhz"] - LOCK_MHZ) > TOLERANCE_MHZ for x in inside)}
            path = RESULTS_DIR / "timings" / f"{row['run_id']}.csv"
            path.parent.mkdir(exist_ok=True)
            with open(path, "w", newline="") as c:
                w = csv.writer(c)
                w.writerow(["frame", "camera", "ready_s", "done_s", "ms"])
                w.writerows([k, "AB"[k % 2] if mode != "max" else "", f"{ready[k] - t0:.6f}", f"{done[k] - t0:.6f}",
                             f"{(done[k] - ready[k]) * 1000:.6f}"] for k in keys)
            f.write(json.dumps(row) + "\n")
            print(row["run_id"], "fps", round(row["fps"], 1), "median", round(row["lat_median_ms"], 3), "p99", round(row["lat_p99_ms"], 3),
                  "missed", missed, "single", single, "util", row["gpu_util_mean_pct"], "W", row["power_mean_w"],
                  "off-lock", row["clock_samples_off_lock"], flush=True)


def check(args):
    frames = u1_run.load_frames()
    rows = []
    with torch.inference_mode():
        b0 = u1_run.B0(u3_engines.engines(args.precision, 1)[0])
        ref_b0 = [u1_run.detections(b0(f)) for f in frames]
        del b0
        torch.cuda.empty_cache()
        got = {}
        for config in CONFIGS:
            engine = u3_engines.engines(args.precision, CONFIGS[config][0])[0]
            slots = make_slots(engine, config)
            ready, done, outs, missed, single = run(slots, frames, schedule("max", len(frames)), None, keep=True)
            order = list(done) == sorted(done)
            got[config] = [tuple(outs[k]) for k in range(len(frames))]
            rows.append({"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "experiment": EXPERIMENT,
                         "precision": args.precision, "config": config, "engine": engine, "frames": len(frames),
                         "frames_returned": len(outs), "returned_in_frame_order": order, "missed": missed,
                         "rule": "detection with score >= 0.5 found again: same class, IoU >= 0.9, score within 0.05",
                         **{f"{k}_vs_b0": v for k, v in u1_run.compare(ref_b0, got[config]).items()},
                         **{f"{k}_vs_b1_ref": v for k, v in u1_run.compare(got["b1-ref"], got[config]).items()},
                         "byte_identical_to_b1_ref": sum(all(torch.equal(a, b) for a, b in zip(x, y))
                                                         for x, y in zip(got["b1-ref"], got[config])),
                         "same_batch_ref": f"b{CONFIGS[config][0]}-ref",
                         "byte_identical_to_same_batch_ref": sum(all(torch.equal(a, b) for a, b in zip(x, y))
                                                                 for x, y in zip(got[f"b{CONFIGS[config][0]}-ref"], got[config])),
                         "status": "valid"})
            print(config, {k: v for k, v in rows[-1].items() if k.startswith(("frames", "returned", "byte", "detections", "found", "new"))},
                  flush=True)
            del slots
            torch.cuda.empty_cache()
    with open(RESULTS_DIR / f"{EXPERIMENT}_check.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def round_(args):
    rid = now().strftime("%Y%m%d-%H%M%S")
    plan = {(p, b): u3_engines.engines(p, b) for p in ("fp16", "int8") for b in (1, 2)}
    for k, es in plan.items():
        if len(es) != 3:
            raise SystemExit(f"{k}: {len(es)} builds, 3 needed")
    for i in range(3):
        for p in ("fp16", "int8"):
            for config in args.configs:
                engine = plan[(p, CONFIGS[config][0])][i]
                cmd = [sys.executable, "scripts/u3_run.py", "measure", "--config", config, "--engine", engine, "--build", str(i + 1),
                       "--round", rid, "--note", f"U3 end-to-end round {rid}"]
                print(now().strftime("%H:%M:%S"), " ".join(cmd[1:]), flush=True)
                subprocess.run(cmd, cwd=ROOT, check=True, env=os.environ | {"PYTHONNOUSERSITE": "1"})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["measure", "check", "round"])
    p.add_argument("--config", choices=CONFIGS)
    p.add_argument("--configs", nargs="+", default=list(CONFIGS))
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
