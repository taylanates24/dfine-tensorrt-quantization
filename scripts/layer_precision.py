"""Dump a TensorRT engine's layers to results/layers/<run_id>.json and summarize their precision.

Build the engine with ProfilingVerbosity.DETAILED, otherwise the inspector only returns layer names.
A layer's precision is taken from the tensor types the inspector reports: the first output's type, or
"mixed(<in>-><out>)" when input and output types differ. With --profile, IProfiler times are added
and the summary also gives each precision's share of the time. Not tested until D1 (no engine in D0).
"""

import argparse
import json
from collections import Counter, defaultdict

from common import LAYERS_DIR


def tensor_type(t):
    return t.get("Datatype") or t.get("DataType") or t.get("Format/Datatype") or "unknown"


def layer_precision(layer):
    outs = [tensor_type(t) for t in layer.get("Outputs", [])]
    ins = [tensor_type(t) for t in layer.get("Inputs", [])]
    if not outs:
        return "none"
    if ins and ins[0] != outs[0]:
        return f"mixed({ins[0]}->{outs[0]})"
    return outs[0]


def inspect(engine):
    import tensorrt as trt

    inspector = engine.create_engine_inspector()
    return json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))


def profile(engine, iters, warmup):
    """Mean per-layer time in ms, from IProfiler on random input. Sync execution is required."""
    import tensorrt as trt
    import torch

    class Profiler(trt.IProfiler):
        def __init__(self):
            super().__init__()
            self.times = defaultdict(list)

        def report_layer_time(self, name, ms):
            self.times[name].append(ms)

    dtypes = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16,
              trt.DataType.INT64: torch.int64, trt.DataType.INT32: torch.int32}
    ctx = engine.create_execution_context()
    keep = []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        t = torch.ones(
            tuple(engine.get_tensor_shape(name)), device="cuda",
            dtype=dtypes[engine.get_tensor_dtype(name)],
        )
        keep.append(t)
        ctx.set_tensor_address(name, t.data_ptr())
    for _ in range(warmup):
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    prof = Profiler()
    ctx.profiler = prof
    for _ in range(iters):
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
    return {k: sum(v) / len(v) for k, v in prof.times.items()}


def summarize(layers, times=None):
    prec = {layer["Name"]: layer_precision(layer) for layer in layers}
    out = {"layers": dict(Counter(prec.values()))}
    if times:
        total = sum(times.values())
        share = defaultdict(float)
        for name, ms in times.items():
            share[prec.get(name, "unmatched")] += ms / total
        out["time_share"] = {k: round(v, 4) for k, v in share.items()}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("engine")
    p.add_argument("--run-id", required=True)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--warmup", type=int, default=50)
    args = p.parse_args()

    import tensorrt as trt

    with open(args.engine, "rb") as f:
        engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(f.read())
    info = inspect(engine)
    layers = info["Layers"]
    if layers and isinstance(layers[0], str):
        raise SystemExit("engine has layer names only, rebuild it with ProfilingVerbosity.DETAILED")
    times = profile(engine, args.iters, args.warmup) if args.profile else None
    summary = summarize(layers, times)
    LAYERS_DIR.mkdir(parents=True, exist_ok=True)
    path = LAYERS_DIR / f"{args.run_id}.json"
    path.write_text(
        json.dumps({"run_id": args.run_id, "summary": summary, "layer_time_ms": times, **info}, indent=1)
    )
    print(path, json.dumps(summary))


if __name__ == "__main__":
    main()
