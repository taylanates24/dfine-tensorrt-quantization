"""U1: end-to-end latency of D-FINE-M at 1920x1088, from a decoded 1920x1080 RGB uint8 frame in RAM to boxes on the CPU.

Engines: the D2b builds at 1920x1088, FP16 (AutoCast) and D2 final INT8, 3 builds each, batch 1, locked clock. Frames: the
200 frames of scripts/u1_frames.py, held in RAM, used in order. Each step is a way to run the same frame -> boxes path:

  b0       the CPU path of pipeline.py with D2b's 1920x1088 pre-processing: PIL image, torchvision resize to 1088x1920
           (PIL bilinear), pil_to_tensor, float / 255, pageable copy to the GPU, the shared TrtBackend, pageable copy of the
           raw outputs back, pipeline.postprocess on the CPU
  b0cv     information only: the same with OpenCV for the CPU pre-processing (cv2.resize INTER_LINEAR, then float / 255)
  pinned   b0's CPU pre-processing written straight into a pinned input buffer, asynchronous copies to and from the GPU
           on one stream, the raw outputs into pinned buffers, postprocess on the CPU
  gpupre   the uint8 frame is copied into a pinned staging buffer and from there to the GPU (6.2 MB). On the GPU: Pillow's
           bilinear resize of 1080 to 1088 rows in Pillow's own integer arithmetic, uint8 -> float / 255 through a table
           made on the CPU, HWC -> CHW into the engine's input, so the input is bit for bit b0's (--gpu-resize pil, the
           default). --gpu-resize interp is the first version: torch interpolate in float, rounded, / 255. Postprocess on
           the CPU
  gpupost  gpupre with pipeline.postprocess on the GPU. Only the 300 final labels, boxes and scores are copied back
  graph    gpupost captured as one CUDA Graph: copy from the fixed pinned staging buffer, pre-processing, engine, postprocess
           and the copies back. Per frame: the frame is copied into the staging buffer, the graph is replayed

Measurements (subcommands):
  measure  one step and engine in a new process: 3 repeats of warmup 200 and 1000 frames, each frame timed from the call
           with the frame in RAM to the boxes on the CPU (latency.timed: synchronize, timer, call, synchronize). Then a
           separate stage breakdown: 1000 frames, every stage between synchronizations, CUDA events around the GPU stages.
           The synchronizations change the total, so totals come from the repeats only. Rows: results/U1.jsonl
  check    build 1 of each precision: every step against b0 on all 200 frames (detections with score >= 0.5 found again:
           same class, IoU >= 0.9, score within 0.05, the rule of D2), and the pre-processed input tensors against b0's.
           Rows: results/U1_check.jsonl
  round    under one GPU lock held by the caller: for build 1, 2, 3, both precisions and every step, `measure` in turn
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as TF
import torchvision.transforms.v2.functional as F
from PIL import Image

from common import RESULTS_DIR, ROOT, now, repo_commit

EXPERIMENT = "U1"
FRAMES = ROOT / "data" / "u1_frames" / "val2017_seed0_n200_1920x1080.npy"
FRAME_H, FRAME_W = 1080, 1920
HEIGHT, WIDTH = 1088, 1920
LOCK_MHZ = 2505
STEPS = ("b0", "b0cv", "pinned", "gpupre", "gpupost", "graph")
OUTPUTS = ("pred_logits", "pred_boxes")


PRECISION_BITS = 22  # Pillow's fixed-point precision for 8-bit resampling (32 - 8 - 2)


def pil_bilinear_coeffs(in_size, out_size):
    """Source rows and fixed-point weights of Pillow's bilinear resample along one axis (precompute_coeffs and
    normalize_coeffs_8bpc of Pillow's Resample.c, box = the whole image). Each output row is
    clip8((2**21 + sum(weight * source row)) >> 22). Checked bit for bit against PIL on the frames by `check`."""
    import math

    scale = in_size / out_size
    filterscale = max(scale, 1.0)
    support = 1.0 * filterscale
    taps = int(math.ceil(support)) * 2 + 1
    rows, weights = np.zeros((out_size, taps), np.int64), np.zeros((out_size, taps), np.int64)
    for out in range(out_size):
        center = (out + 0.5) * scale
        first = max(int(center - support + 0.5), 0)
        count = min(int(center + support + 0.5), in_size) - first
        w = [max(0.0, 1.0 - abs((x + first - center + 0.5) / filterscale)) for x in range(count)]
        total = sum(w)
        w = [v / total for v in w] if total != 0.0 else w
        rows[out] = first
        for x, v in enumerate(w):
            rows[out, x] = first + x
            weights[out, x] = int(-0.5 + v * (1 << PRECISION_BITS)) if v < 0 else int(0.5 + v * (1 << PRECISION_BITS))
    return rows, weights


def d2b_preprocess(img):
    from d2b_run import preprocess

    return preprocess(img)


class Engine:
    """A TensorRT engine with fixed device buffers for its input and outputs, all FP32 (the models keep FP32 I/O)."""

    def __init__(self, path):
        import tensorrt as trt

        with open(path, "rb") as f:
            self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        for n in names:
            if self.engine.get_tensor_dtype(n) != trt.DataType.FLOAT:
                raise SystemExit(f"{n} is not FP32")
        self.x = torch.empty((1, 3, HEIGHT, WIDTH), dtype=torch.float32, device="cuda")
        self.ctx.set_input_shape("images", tuple(self.x.shape))
        self.ctx.set_tensor_address("images", self.x.data_ptr())
        self.out = {}
        for n in OUTPUTS:
            self.out[n] = torch.empty(tuple(self.ctx.get_tensor_shape(n)), dtype=torch.float32, device="cuda")
            self.ctx.set_tensor_address(n, self.out[n].data_ptr())

    def run(self, stream):
        if not self.ctx.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")


class Stages:
    """Times one stage at a time: synchronize, timer, stage, synchronize. GPU stages also get CUDA events."""

    def __init__(self):
        self.wall, self.gpu = {}, {}
        self.events = []

    def __call__(self, name, fn, stream=None):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if stream is not None:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(stream)
        out = fn()
        if stream is not None:
            b.record(stream)
        torch.cuda.synchronize()
        self.wall[name] = (time.perf_counter() - t0) * 1000
        if stream is not None:
            self.gpu[name] = a.elapsed_time(b)
        return out


class B0:
    """pipeline.py's steps: TrtBackend, pageable copies, postprocess on the CPU."""

    def __init__(self, path):
        from pipeline import TrtBackend

        self.backend = TrtBackend(path)
        self.size = torch.tensor([[FRAME_W, FRAME_H]])

    def prepare(self, frame):
        return d2b_preprocess(Image.fromarray(frame))

    def __call__(self, frame):
        from pipeline import postprocess

        logits, boxes = self.backend(self.prepare(frame)[None].cuda())
        return postprocess(logits.cpu(), boxes.cpu(), self.size)

    def stages(self, frame, s):
        from pipeline import postprocess

        cur = torch.cuda.current_stream()
        x = s("pre_cpu", lambda: self.prepare(frame))
        xg = s("h2d", lambda: x[None].cuda(), cur)
        logits, boxes = s("model", lambda: self.backend(xg), cur)
        lc, bc = s("d2h", lambda: (logits.cpu(), boxes.cpu()), cur)
        return s("post_cpu", lambda: postprocess(lc, bc, self.size))


class B0cv(B0):
    """Information only: OpenCV for the CPU pre-processing."""

    def prepare(self, frame):
        import cv2

        resized = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy(resized).permute(2, 0, 1).float().div_(255.0).contiguous()


class Pinned:
    """CPU pre-processing into a pinned buffer, asynchronous copies on one stream, raw outputs into pinned buffers."""

    def __init__(self, path):
        self.eng = Engine(path)
        self.stream = torch.cuda.Stream()
        self.x = torch.empty((1, 3, HEIGHT, WIDTH), dtype=torch.float32).pin_memory()
        self.host = {n: torch.empty(t.shape, dtype=t.dtype).pin_memory() for n, t in self.eng.out.items()}
        self.size = torch.tensor([[FRAME_W, FRAME_H]])

    def prepare(self, frame):
        """b0's steps (d2b_run.preprocess), with the uint8 to float step written into the pinned buffer."""
        img = F.resize(Image.fromarray(frame).convert("RGB"), [HEIGHT, WIDTH])
        torch.div(F.pil_to_tensor(img), 255.0, out=self.x[0])

    def h2d(self):
        self.eng.x.copy_(self.x, non_blocking=True)

    def d2h(self):
        for n, t in self.eng.out.items():
            self.host[n].copy_(t, non_blocking=True)

    def post_cpu(self):
        from pipeline import postprocess

        return postprocess(self.host["pred_logits"], self.host["pred_boxes"], self.size)

    def __call__(self, frame):
        self.prepare(frame)
        with torch.cuda.stream(self.stream):
            self.h2d()
            self.eng.run(self.stream)
            self.d2h()
        self.stream.synchronize()
        return self.post_cpu()

    def stages(self, frame, s):
        st = self.stream
        s("pre_cpu", lambda: self.prepare(frame))
        with torch.cuda.stream(st):
            s("h2d", self.h2d, st)
            s("model", lambda: self.eng.run(st), st)
            s("d2h", self.d2h, st)
        return s("post_cpu", self.post_cpu)


class GpuPre(Pinned):
    """The uint8 frame goes to the GPU through a pinned staging buffer. Pre-processing on the GPU, postprocess on the CPU.

    resize "pil" (used for the measurements): Pillow's bilinear resample of 1080 to 1088 rows in Pillow's own integer
    arithmetic (pil_bilinear_coeffs), then uint8 -> float / 255 through a 256-entry table computed on the CPU with b0's
    expression, then HWC -> CHW into the engine's input. The engine input is then bit for bit b0's.
    resize "interp": the first version, torch interpolate (bilinear, align_corners=False) in float, rounded, / 255.
    """

    resize = "pil"

    def __init__(self, path):
        super().__init__(path)
        self.u8 = torch.empty((FRAME_H, FRAME_W, 3), dtype=torch.uint8).pin_memory()
        self.u8_np = self.u8.numpy()
        self.u8_gpu = torch.empty((FRAME_H, FRAME_W, 3), dtype=torch.uint8, device="cuda")
        rows, weights = pil_bilinear_coeffs(FRAME_H, HEIGHT)
        self.rows = torch.from_numpy(rows).cuda()
        self.weights = torch.from_numpy(weights).to(torch.int32).cuda()
        self.lut = (torch.arange(256, dtype=torch.uint8).float() / 255.0).cuda()

    def stage(self, frame):
        np.copyto(self.u8_np, frame)

    def h2d(self):
        self.u8_gpu.copy_(self.u8, non_blocking=True)

    def pre_gpu(self):
        if self.resize == "interp":
            t = self.u8_gpu.permute(2, 0, 1)[None].float()
            t = TF.interpolate(t, size=(HEIGHT, WIDTH), mode="bilinear", align_corners=False)
            torch.div(t.round_(), 255.0, out=self.eng.x)
            return
        src = self.u8_gpu.to(torch.int32)
        acc = torch.full((HEIGHT, FRAME_W, 3), 1 << (PRECISION_BITS - 1), dtype=torch.int32, device="cuda")
        for k in range(self.rows.shape[1]):
            acc += src.index_select(0, self.rows[:, k]) * self.weights[:, k].view(-1, 1, 1)
        acc.bitwise_right_shift_(PRECISION_BITS).clamp_(0, 255)
        x = self.lut.index_select(0, acc.view(-1)).view(HEIGHT, FRAME_W, 3)
        self.eng.x[0].copy_(x.permute(2, 0, 1))

    def __call__(self, frame):
        self.stage(frame)
        with torch.cuda.stream(self.stream):
            self.h2d()
            self.pre_gpu()
            self.eng.run(self.stream)
            self.d2h()
        self.stream.synchronize()
        return self.post_cpu()

    def stages(self, frame, s):
        st = self.stream
        s("stage", lambda: self.stage(frame))
        with torch.cuda.stream(st):
            s("h2d", self.h2d, st)
            s("pre_gpu", self.pre_gpu, st)
            s("model", lambda: self.eng.run(st), st)
            s("d2h", self.d2h, st)
        return s("post_cpu", self.post_cpu)


class GpuPost(GpuPre):
    """gpupre with postprocess on the GPU. Only the final labels, boxes and scores are copied back."""

    def __init__(self, path):
        super().__init__(path)
        self.size_gpu = self.size.cuda()
        self.final = [torch.empty((1, 300), dtype=torch.int64).pin_memory(), torch.empty((1, 300, 4)).pin_memory(),
                      torch.empty((1, 300)).pin_memory()]
        self.result = None

    def post_gpu(self):
        from pipeline import postprocess

        self.result = postprocess(self.eng.out["pred_logits"], self.eng.out["pred_boxes"], self.size_gpu)

    def d2h(self):
        for h, t in zip(self.final, self.result):
            h.copy_(t, non_blocking=True)

    def __call__(self, frame):
        self.stage(frame)
        with torch.cuda.stream(self.stream):
            self.h2d()
            self.pre_gpu()
            self.eng.run(self.stream)
            self.post_gpu()
            self.d2h()
        self.stream.synchronize()
        return self.final

    def stages(self, frame, s):
        st = self.stream
        s("stage", lambda: self.stage(frame))
        with torch.cuda.stream(st):
            s("h2d", self.h2d, st)
            s("pre_gpu", self.pre_gpu, st)
            s("model", lambda: self.eng.run(st), st)
            s("post_gpu", self.post_gpu, st)
            s("d2h", self.d2h, st)
        return self.final


class Graph(GpuPost):
    """gpupost as one CUDA Graph, captured on the step's stream after one eager run."""

    def __init__(self, path, capture_mode="global"):
        super().__init__(path)
        GpuPost.__call__(self, np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8))  # one eager run before the capture
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream, capture_error_mode=capture_mode):
            self.h2d()
            self.pre_gpu()
            self.eng.run(self.stream)
            self.post_gpu()
            self.d2h()
        torch.cuda.synchronize()

    def replay(self):
        # replay() launches on the current stream, so the graph's own stream is made current (as d4b_run.Graphs)
        with torch.cuda.stream(self.stream):
            self.graph.replay()

    def __call__(self, frame):
        self.stage(frame)
        self.replay()
        self.stream.synchronize()
        return self.final

    def stages(self, frame, s):
        s("stage", lambda: self.stage(frame))
        s("graph", self.replay, self.stream)
        return self.final


CLASSES = {"b0": B0, "b0cv": B0cv, "pinned": Pinned, "gpupre": GpuPre, "gpupost": GpuPost, "graph": Graph}


def engines(precision):
    import d4_run

    return d4_run.group("fp16-1920" if precision == "fp16" else "d2final-1920")


def build_info(engine):
    info = json.loads((ROOT / engine).with_suffix(".json").read_text())
    return info["build_run_id"], info["precision"]


def load_frames():
    t = time.perf_counter()
    frames = np.load(FRAMES)
    print(f"frames {frames.shape} in RAM, {time.perf_counter() - t:.1f} s", flush=True)
    return frames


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
    frames = load_frames()
    step = CLASSES[args.step](args.engine)
    tmp = tempfile.TemporaryDirectory()
    sampler = Sampler(Path(tmp.name) / "gpu.csv")
    done = []
    with torch.inference_mode():
        for r in range(1, args.repeats + 1):
            start, t0 = latency.nvml_state(), time.perf_counter()
            ms, starts = latency.timed(step, frames, args.warmup, args.iters)
            done.append(("latency", r, ms, starts, start, latency.nvml_state(), t0, time.perf_counter()))
        # stage breakdown, a separate measurement
        start, t0 = latency.nvml_state(), time.perf_counter()
        for i in range(args.warmup):
            step(frames[i % len(frames)])
        per = []
        for i in range(args.iters):
            s = Stages()
            step.stages(frames[i % len(frames)], s)
            per.append(s)
        done.append(("stages", 1, per, None, start, latency.nvml_state(), t0, time.perf_counter()))
    samples = sampler.rows()
    if args.no_write:
        for kind, r, data, *_ in done:
            print(kind, r, round(float(np.median(data)), 3) if kind == "latency" else
                  {n: round(float(np.median([x.wall[n] for x in data])), 3) for n in data[0].wall})
        return
    stamp = now().strftime("%Y%m%d-%H%M%S")
    base = {"experiment": EXPERIMENT, "repo_commit": repo_commit(), "step": args.step, "precision": precision,
            "engine": args.engine, "build_run_id": build_run_id, "build": args.build, "round": args.round,
            "input": f"{FRAME_W}x{FRAME_H} uint8 RGB frame -> {WIDTH}x{HEIGHT} engine input", "batch": 1,
            "warmup": args.warmup, "iters": args.iters, "frames": len(frames), "frames_file": str(FRAMES.relative_to(ROOT)),
            "clock_mode": "locked", "lock_gr_mhz": LOCK_MHZ, "lock_check": {k: v for k, v in evidence.items() if k != "limits"},
            "gpu_resize": GpuPre.resize if args.step in ("gpupre", "gpupost", "graph") else None,
            "torch_threads": torch.get_num_threads(), "tensorrt": __import__("tensorrt").__version__, "torch": torch.__version__,
            "status": "valid", "note": args.note}
    with open(RESULTS_DIR / f"{EXPERIMENT}.jsonl", "a") as f:
        for kind, r, data, starts, s0, s1, t0, t1 in done:
            inside = [x for x in samples if t0 <= x["t"] <= t1]
            row = {"date": now().isoformat(timespec="seconds"), "run_id": f"U1_{args.step}_{precision}_b{args.build}_{stamp}_{kind}_r{r}",
                   **base, "kind": kind, "repeat": r, "repeat_start": s0, "repeat_end": s1, "clock_samples": len(inside),
                   "clock_samples_off_lock": sum(abs(x["gr_mhz"] - LOCK_MHZ) > TOLERANCE_MHZ for x in inside)}
            if kind == "latency":
                row.update(lat_median_ms=float(np.median(data)), lat_p95_ms=float(np.percentile(data, 95)),
                           lat_mean_ms=float(np.mean(data)), fps=1000 / float(np.mean(data)))
                path = RESULTS_DIR / "timings" / f"{row['run_id']}.csv"
                path.parent.mkdir(exist_ok=True)
                with open(path, "w", newline="") as c:
                    w = csv.writer(c)
                    w.writerow(["i", "start_s", "ms"])
                    w.writerows([i, f"{s - t0:.6f}", f"{v:.6f}"] for i, (v, s) in enumerate(zip(data, starts)))
                print(row["run_id"], round(row["lat_median_ms"], 3), "p95", round(row["lat_p95_ms"], 3), "fps", round(row["fps"], 1),
                      "off-lock", row["clock_samples_off_lock"], "/", row["clock_samples"], flush=True)
            else:
                names = list(data[0].wall)
                row["stages_wall_ms"] = {n: {"median": float(np.median([s.wall[n] for s in data])),
                                             "mean": float(np.mean([s.wall[n] for s in data]))} for n in names}
                row["stages_gpu_ms"] = {n: {"median": float(np.median([s.gpu[n] for s in data])),
                                            "mean": float(np.mean([s.gpu[n] for s in data]))} for n in data[0].gpu}
                row["stages_total_wall_median_ms"] = float(np.median([sum(s.wall.values()) for s in data]))
                print(row["run_id"], {n: round(v["median"], 3) for n, v in row["stages_wall_ms"].items()},
                      "gpu", {n: round(v["median"], 3) for n, v in row["stages_gpu_ms"].items()}, flush=True)
            f.write(json.dumps(row) + "\n")


def detections(out):
    labels, boxes, scores = (t[0].clone().cpu() for t in out)
    return labels, boxes, scores


def compare(a, b):
    """D2's rule: a detection of a with score >= 0.5 is found again in b if b has one with the same class, IoU >= 0.9
    and a score within 0.05. New: detections of b with score >= 0.5 that a does not have by the same rule."""
    from torchvision.ops import box_iou

    def hit(c1, x1, s1, c2, x2, s2):
        keep = s1 >= 0.5
        return ((box_iou(x1[keep], x2) >= 0.9) & (c1[keep][:, None] == c2[None])
                & ((s1[keep][:, None] - s2[None]).abs() <= 0.05)).any(1)

    found = total = new = 0
    for (ca, xa, sa), (cb, xb, sb) in zip(a, b):
        h = hit(ca, xa, sa, cb, xb, sb)
        found, total = found + int(h.sum()), total + len(h)
        new += int((~hit(cb, xb, sb, ca, xa, sa)).sum())
    return {"detections_b0": total, "found_again": found, "new_detections": new}


def check(args):
    """Every step against b0 on all 200 frames, build 1 of the given precision, and the engine inputs against b0's."""
    frames = load_frames()
    engine = engines(args.precision)[0]
    build_run_id, precision = build_info(engine)
    outs, inputs = {}, {}
    with torch.inference_mode():
        for name in STEPS:
            step = CLASSES[name](engine)
            outs[name] = [detections(step(f)) for f in frames]
            # the engine input of the first 20 frames, as the step makes it
            xs = []
            for f in frames[:20]:
                xs.append(_input_of(step, f))
            inputs[name] = xs
            del step
            torch.cuda.empty_cache()
    rows = []
    for name in STEPS[1:]:
        d = [(a - b).abs() for a, b in zip(inputs["b0"], inputs[name])]
        rows.append({
            "date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "experiment": EXPERIMENT,
            "precision": precision, "engine": engine, "build_run_id": build_run_id, "step": name, "against": "b0",
            "gpu_resize": GpuPre.resize if name in ("gpupre", "gpupost", "graph") else None,
            "input_bit_identical_frames": sum(bool((x == 0).all()) for x in d),
            "frames": len(frames), "rule": "detection with score >= 0.5 found again: same class, IoU >= 0.9, score within 0.05",
            **compare(outs["b0"], outs[name]),
            "input_frames": len(d), "input_max_abs_diff_x255": float(max(x.max() for x in d) * 255),
            "input_mean_abs_diff_x255": float(sum(x.mean() for x in d) / len(d) * 255),
            "input_share_values_different": float(sum((x > 0).float().mean() for x in d) / len(d)),
            "input_share_values_diff_over_1_of_255": float(sum((x * 255 > 1.0001).float().mean() for x in d) / len(d)),
            "status": "valid"})
        print(name, {k: v for k, v in rows[-1].items() if k.startswith(("detections", "found", "new", "input"))}, flush=True)
    with open(RESULTS_DIR / f"{EXPERIMENT}_check.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _input_of(step, frame):
    """The engine input a step makes for this frame, on the CPU."""
    if isinstance(step, B0):
        return step.prepare(frame)[None].clone()
    if type(step) is Pinned:
        step.prepare(frame)
        return step.x.clone()
    step.stage(frame)
    with torch.cuda.stream(step.stream):
        step.h2d()
        step.pre_gpu()
    step.stream.synchronize()
    return step.eng.x.cpu()


def round_(args):
    rid = now().strftime("%Y%m%d-%H%M%S")
    plan = {p: engines(p) for p in ("fp16", "int8")}
    for p, es in plan.items():
        if len(es) != 3:
            raise SystemExit(f"{p}: {len(es)} builds, 3 needed")
    for i in range(3):
        for p in ("fp16", "int8"):
            for step in args.steps:
                cmd = [sys.executable, "scripts/u1_run.py", "measure", "--step", step, "--engine", plan[p][i], "--build", str(i + 1),
                       "--round", rid, "--note", f"U1 round {rid}"]
                print(now().strftime("%H:%M:%S"), " ".join(cmd[1:]), flush=True)
                subprocess.run(cmd, cwd=ROOT, check=True, env=os.environ | {"PYTHONNOUSERSITE": "1"})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["measure", "check", "round"])
    p.add_argument("--step", choices=STEPS)
    p.add_argument("--steps", nargs="+", default=list(STEPS))
    p.add_argument("--engine")
    p.add_argument("--precision", choices=["fp16", "int8"])
    p.add_argument("--build", type=int, default=0)
    p.add_argument("--round", default="")
    p.add_argument("--note", default="")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--gpu-resize", choices=["pil", "interp"], default="pil")
    p.add_argument("--no-write", action="store_true", help="measure only: print, write nothing (for a trial run)")
    args = p.parse_args()
    GpuPre.resize = args.gpu_resize
    {"measure": measure, "check": check, "round": round_}[args.cmd](args)


if __name__ == "__main__":
    main()
