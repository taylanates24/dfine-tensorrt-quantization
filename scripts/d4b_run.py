"""D4b: encoder-noattn at 1920x1088, and model-only latency with CUDA Graphs (a protocol variant, its own table).

  derive    encoder-noattn at 1920x1088 from the full 1920 calibration of D4 (d2_derive.py, same patterns as D2), and
            --check of its scales against the D2b model, as for D2 final in D4
  build     one build (--index 1 to 3) at the locked clock, rows in results/D4b.jsonl
  eval      full val2017 mAP of build 1 with the 1920x1088 pre-processing (information only)
  ort       the same Q/DQ model in ONNX Runtime, results/D4b_ort.jsonl
  graph     model-only latency of one engine without and with a CUDA Graph, repeats in turn, results/D4b_graph.jsonl
  check     outputs of the graph and of the plain call on the same inputs, results/D4b_graph_check.jsonl
  round     one session, in turn: for build 1, 2, 3 and every configuration and input size, latency.py (protocol) and then
            `graph`. Held under one GPU lock by the caller
  profile   per-layer times (IProfiler) of build 1 of the 1920 configurations, results/D4b_profile.jsonl

The graph measurement copies latency.py's model-only measurement: the same 64 val images pre-processed and on the GPU,
warmup 200, 1000 timed calls, 3 repeats, the shared TrtBackend and latency.timed (synchronize, timer, call, synchronize).
Without a graph the call is TrtBackend.__call__. With a graph the call does the same stream handshake, but
execute_async_v3 is replaced by the replay of a CUDA Graph captured from execute_async_v3 on the backend's stream. A
graph keeps the tensor addresses of its capture, so one graph is captured per input image (64), each after binding that
image, and the call replays the graph of its input. No copy is added. The shared scripts are not changed.
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import d2_engine
import d4_run
from common import RESULTS_DIR, ROOT, now, repo_commit

EXPERIMENT = "D4b"
HI = "1920x1088"
TAG = f"{HI}-encoder-noattn-entropy-n500"
STRIP = ["/model/backbone/", "/model/decoder/", r".*self_attn/MatMul_[34]$"]  # as D2_kademeli_quantize_encoder-noattn
CONFIGS = ("fp16", "d2final", "encnoattn")


def py(*cmd):
    print(now().strftime("%H:%M:%S"), " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)


def rows(name):
    path = RESULTS_DIR / name
    return [json.loads(x) for x in open(path)] if path.exists() else []


def engines(config, size):
    """Builds 1 to 3 of a configuration at an input size."""
    if config == "encnoattn":
        return (d4_run.builds("encoder-noattn-entropy-n500", "D2_kademeli.jsonl") if size == 640
                else d4_run.builds(TAG, f"{EXPERIMENT}.jsonl"))
    return d4_run.group(config + ("-1920" if size == 1920 else ""))


def derive(args):
    py("scripts/d2_derive.py", "--base", d4_run.BASE_1920, "--strip", *STRIP, "--tag", TAG, "--experiment", EXPERIMENT)
    py("scripts/d2_derive.py", "--base", d4_run.BASE_1920, "--strip", *STRIP, "--check", f"D2b_quantize_{HI}-{d4_run.D2_FINAL}.json")


def build(args):
    d2_engine.EXPERIMENT = EXPERIMENT
    d2_engine.build(d4_run.engine_args(TAG, args.index))


def evaluate(args):
    import eval_coco

    d2_engine.EXPERIMENT = EXPERIMENT
    d4_run.use_1920_preprocess(eval_coco)
    d2_engine.evaluate(d4_run.engine_args(TAG, 1))


def ort(args):
    import d2_diag
    import eval_coco

    d4_run.use_1920_preprocess(eval_coco)
    sys.argv = ["d2_diag.py", f"engines/D2_onnx/dfine-m_int8_{TAG}.onnx", "--backend", "ort", "--label", "onnxruntime 1920x1088",
                "--out", str(RESULTS_DIR / f"{EXPERIMENT}_ort.jsonl")]
    d2_diag.main()


def inputs(size):
    """latency.py's model-only inputs: the first 64 val2017 files, pre-processed, one tensor each on the GPU."""
    import torch
    from PIL import Image

    import latency
    from common import COCO_DIR

    if size == 1920:
        d4_run.use_1920_preprocess(latency)
    files = sorted((COCO_DIR / "val2017").glob("*.jpg"))[:64]
    return [torch.stack([latency.preprocess(Image.open(f).convert("RGB"))]).cuda() for f in files]


class Graphs:
    """One CUDA Graph per input tensor, each captured from execute_async_v3 on the backend's stream."""

    def __init__(self, backend, xs, mode):
        import torch

        self.backend, self.graphs = backend, {}
        for x in xs:
            backend(x)  # binds this input's address, as the plain call does, and runs once before capture
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=backend.stream, capture_error_mode=mode):
                if not backend.context.execute_async_v3(backend.stream.cuda_stream):
                    raise RuntimeError("TensorRT execution failed during capture")
            self.graphs[x.data_ptr()] = g
        torch.cuda.synchronize()

    def __call__(self, x):
        import torch

        b = self.backend
        b.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(b.stream):
            self.graphs[x.data_ptr()].replay()
        torch.cuda.current_stream().wait_stream(b.stream)
        return b.outputs["pred_logits"], b.outputs["pred_boxes"]


def size_of(engine):
    return 1920 if HI in Path(engine).name else 640


def check(args):
    """Byte comparison of plain and graph outputs on all 64 inputs, after the graphs are captured."""
    import torch

    from pipeline import TrtBackend

    xs = inputs(size_of(args.engine))
    backend = TrtBackend(args.engine)
    graphs = Graphs(backend, xs, args.capture_mode)
    same, worst = 0, {"pred_logits": 0.0, "pred_boxes": 0.0}
    for x in xs:
        a = [t.clone() for t in backend(x)]
        torch.cuda.synchronize()
        b = [t.clone() for t in graphs(x)]
        torch.cuda.synchronize()
        same += all(torch.equal(p, q) for p, q in zip(a, b))
        for k, p, q in zip(worst, a, b):
            worst[k] = max(worst[k], float((p.float() - q.float()).abs().max()))
    row = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "engine": args.engine,
           "inputs": len(xs), "byte_identical_inputs": same, "max_abs_diff": worst, "capture_mode": args.capture_mode, "status": "valid"}
    with open(RESULTS_DIR / f"{EXPERIMENT}_graph_check.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(row)


def graph(args):
    """Model-only latency without and with a graph, repeats in turn (plain r1, graph r1, plain r2, ...)."""
    import numpy as np
    import torch

    import latency
    from gpu_clock import TOLERANCE_MHZ, Sampler, check_lock
    from pipeline import TrtBackend

    idle = latency.gpu_state()
    if idle and int(idle["util_pct"]) > 10:
        raise SystemExit("GPU is busy")
    locked, evidence = check_lock(d2_engine.LOCK_MHZ)
    if not locked:
        raise SystemExit(f"GPU clock is not locked: {evidence}")
    info = json.loads((ROOT / args.engine).with_suffix(".json").read_text())
    xs = inputs(size_of(args.engine))
    backend = TrtBackend(args.engine)
    t = time.perf_counter()
    graphs = Graphs(backend, xs, args.capture_mode)
    capture_s = time.perf_counter() - t
    tmp = tempfile.TemporaryDirectory()
    sampler = Sampler(Path(tmp.name) / "gpu.csv")
    done = []
    with torch.inference_mode():
        for r in range(1, args.repeats + 1):
            for mode, fn in (("plain", backend), ("graph", graphs)):
                start = latency.nvml_state()
                t0 = time.perf_counter()
                ms, _ = latency.timed(fn, xs, args.warmup, args.iters)
                done.append((mode, r, ms, start, latency.nvml_state(), t0, time.perf_counter()))
    samples = sampler.rows()
    with open(RESULTS_DIR / f"{EXPERIMENT}_graph.jsonl", "a") as f:
        for mode, r, ms, start, end, t0, t1 in done:
            inside = [s for s in samples if t0 <= s["t"] <= t1]
            row = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "engine": args.engine,
                   "build_run_id": info.get("build_run_id"), "precision": info.get("precision"), "input": size_of(args.engine),
                   "config": args.config, "build": args.build, "round": args.round, "mode": mode, "repeat": r,
                   "warmup": args.warmup, "iters": args.iters, "images": len(xs), "graphs": len(graphs.graphs),
                   "capture_s": capture_s, "capture_mode": args.capture_mode,
                   "lat_model_median_ms": float(np.median(ms)), "lat_model_p95_ms": float(np.percentile(ms, 95)),
                   "lat_model_mean_ms": float(np.mean(ms)), "clock_mode": "locked", "lock_gr_mhz": d2_engine.LOCK_MHZ,
                   "clock_samples": len(inside), "clock_samples_off_lock": sum(abs(s["gr_mhz"] - d2_engine.LOCK_MHZ) > TOLERANCE_MHZ for s in inside),
                   "repeat_start": start, "repeat_end": end, "lock_check": {k: v for k, v in evidence.items() if k != "limits"},
                   "status": "valid"}
            f.write(json.dumps(row) + "\n")
            print(mode, r, round(row["lat_model_median_ms"], 3), "off-lock", row["clock_samples_off_lock"], "/", row["clock_samples"], flush=True)


def round_(args):
    rid = now().strftime("%Y%m%d-%H%M%S")
    plan = {(c, s): engines(c, s) for s in (640, 1920) for c in CONFIGS}
    for k, es in plan.items():
        if len(es) != 3:
            raise SystemExit(f"{k}: {len(es)} builds, 3 needed")
    note = f"D4b round {rid}, latency.py and the graph measurement in turn."
    for i in range(3):
        for (c, s), es in plan.items():
            py("scripts/d4b_run.py", "latency-engine", "--engine", es[i], "--note", f"{c}-{s}, build {i + 1}. {note}")
            py("scripts/d4b_run.py", "graph", "--engine", es[i], "--config", c, "--build", str(i + 1), "--round", rid,
               "--capture-mode", args.capture_mode)


def latency_engine(args):
    d4_run.EXPERIMENT = EXPERIMENT
    d4_run.latency_engine(args)


def profile(args):
    from d2_kademeli import profile_engines

    es = [engines(c, 1920)[0] for c in CONFIGS]
    profile_engines(es + es[::-1] + es + es[::-1], 200, out=f"{EXPERIMENT}_profile.jsonl")


def main():
    steps = {"derive": derive, "build": build, "eval": evaluate, "ort": ort, "graph": graph, "check": check,
             "round": round_, "latency-engine": latency_engine, "profile": profile}
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=steps)
    p.add_argument("--index", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--engine")
    p.add_argument("--config", default="")
    p.add_argument("--build", type=int, default=0)
    p.add_argument("--round", default="")
    p.add_argument("--note", default="")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--capture-mode", choices=["global", "thread_local", "relaxed"], default="global")
    args = p.parse_args()
    steps[args.step](args)


if __name__ == "__main__":
    main()
