"""Dump a TensorRT engine's layers to results/layers/<run_id>.json and summarize their precision.

Build the engine with ProfilingVerbosity.DETAILED, otherwise the inspector only returns layer names.
The summary sorts every layer into one class, from the tensor types the inspector reports:
  Float, Half, Int8, ...   all its floating-point and INT8 tensors have this type
  Float+Half, ...          it reads or writes more than one of these types, e.g. a cast
  other                    it only touches integer or bool tensors
  sync, noop               stream signal/wait layers and NoOp layers, which run no kernel
tf32_kernels counts the layers whose kernel name contains "tf32". Their tensors are still Float.
With --profile, IProfiler times are added, with each class's share of the time.
"""

import argparse
import json
import re
from collections import Counter, defaultdict

from common import LAYERS_DIR


INDEX_TYPES = ("Int64", "Int32", "Bool", "UInt8")
TYPE_WORDS = {"half": "Half", "fp16": "Half", "float": "Float", "fp32": "Float", "int8": "Int8", "int32": "Int32",
              "int64": "Int64", "bool": "Bool", "uint8": "UInt8", "bfloat16": "BFloat16", "bf16": "BFloat16"}


def tensor_type(t):
    """TensorRT 11 writes the type to "Datatype"; TensorRT 10 writes "Format/Datatype", which can also name the format,
    e.g. "Channel major FP16 format where channel % 8 == 0" (D2yan, reports/D2yan_2026-12-17.md)."""
    if t.get("Datatype"):
        return t["Datatype"]
    value = t.get("Format/Datatype") or ""
    for word in re.findall(r"[A-Za-z0-9]+", value):
        if word.lower() in TYPE_WORDS:
            return TYPE_WORDS[word.lower()]
    return f"unknown({value})" if value else "unknown"


def layer_precision(layer):
    if layer["LayerType"] in ("signal", "wait"):
        return "sync"
    if layer["LayerType"] == "NoOp":
        return "noop"
    types = {tensor_type(t) for t in layer.get("Inputs", []) + layer.get("Outputs", [])}
    return "+".join(sorted(types.difference(INDEX_TYPES))) or "other"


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
    out = {
        "layers": dict(Counter(prec.values()).most_common()),
        "tf32_kernels": sum("tf32" in (layer.get("TacticName") or "").lower() for layer in layers),
    }
    if times:
        total = sum(times.values())
        share = defaultdict(float)
        for name, ms in times.items():
            share[prec.get(name, "unmatched")] += ms / total
        out["time_share"] = {k: round(v, 4) for k, v in share.items()}
    return out


def dump(engine, run_id, iters=0, warmup=50):
    """Write results/layers/<run_id>.json and return the summary. iters > 0 also profiles the layers."""
    info = inspect(engine)
    layers = info["Layers"]
    if layers and isinstance(layers[0], str):
        raise SystemExit("engine has layer names only, rebuild it with ProfilingVerbosity.DETAILED")
    times = profile(engine, iters, warmup) if iters else None
    summary = summarize(layers, times)
    LAYERS_DIR.mkdir(parents=True, exist_ok=True)
    path = LAYERS_DIR / f"{run_id}.json"
    path.write_text(json.dumps({"run_id": run_id, "summary": summary, "layer_time_ms": times, **info}, indent=1))
    print(path, json.dumps(summary))
    return summary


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
    dump(engine, args.run_id, args.iters if args.profile else 0, args.warmup)


if __name__ == "__main__":
    main()
