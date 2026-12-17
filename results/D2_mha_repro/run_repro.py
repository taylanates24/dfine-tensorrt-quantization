"""TensorRT computes a wrong result for an INT8 self-attention whose value projection is INT8 too.

    python run_repro.py          needs: tensorrt, onnx, onnxruntime, numpy, torch (only for CUDA memory)

Runs int8_self_attention.onnx in ONNX Runtime (CPU, no graph optimizations) and in three TensorRT engines:
  as is                 the model unchanged
  value exposed         the value tensor after its Q/DQ is a second output. No value or scale changes
  value from outside    the value projection is cut off and its result is a network input
Error = ||TensorRT - ONNX Runtime|| / ||ONNX Runtime||. It also calculates the attention in NumPy with the value tensor
written and read in different memory orders, to see whether one of them is what the faulty engine returns. Writes result.json.
"""

import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import tensorrt as trt
import torch
from onnx import numpy_helper
from onnx.utils import Extractor

HERE = Path(__file__).resolve().parent
VALUE, VALUE_DQ = "Transpose_3_output_0", "Transpose_3_output_0_DequantizeLinear_Output"


def run_ort(model, feeds):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
    names = [o.name for o in s.get_outputs()]
    return dict(zip(names, s.run(names, {i.name: feeds[i.name] for i in s.get_inputs()})))


def run_trt(model, feeds):
    log = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(log)
    network = builder.create_network()
    parser = trt.OnnxParser(network, log)
    if not parser.parse(model.SerializeToString()):
        raise SystemExit(str(parser.get_error(0)))
    config = builder.create_builder_config()
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    engine = trt.Runtime(log).deserialize_cuda_engine(bytes(builder.build_serialized_network(network, config)))
    ctx = engine.create_execution_context()
    types = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
    buf = {}
    for i in range(engine.num_io_tensors):
        n = engine.get_tensor_name(i)
        if n in feeds:
            buf[n] = torch.from_numpy(feeds[n]).cuda().contiguous()
        else:
            buf[n] = torch.zeros(tuple(engine.get_tensor_shape(n)), dtype=types[engine.get_tensor_dtype(n)], device="cuda")
        ctx.set_tensor_address(n, buf[n].data_ptr())
    ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    layers = json.loads(engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))["Layers"]
    layers = [{"name": x["Name"], "type": x["LayerType"], "kernel": x.get("TacticName", ""),
               "inputs": [[t["Name"], t.get("Datatype"), t.get("Dimensions"), t.get("Format")] for t in x["Inputs"]],
               "outputs": [[t["Name"], t.get("Datatype"), t.get("Dimensions"), t.get("Format")] for t in x["Outputs"]]}
              for x in layers if x["LayerType"] not in ("signal", "wait", "NoOp")]
    return {n: t.cpu().numpy() for n, t in buf.items() if n not in feeds}, layers


def error(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    model = onnx.load(str(HERE / "int8_self_attention.onnx"))
    feeds = dict(np.load(HERE / "inputs.npz"))
    info = {v.name: v for v in onnx.shape_inference.infer_shapes(model).graph.value_info}

    exposed = onnx.ModelProto()
    exposed.CopyFrom(model)
    exposed.graph.output.append(info[VALUE_DQ])
    inner = run_ort(exposed, feeds)
    full = onnx.ModelProto()
    full.CopyFrom(model)
    full.graph.output.extend([info[VALUE], info["Softmax_output_0_DequantizeLinear_Output"]])
    ref = run_ort(full, feeds)
    outside = Extractor(onnx.shape_inference.infer_shapes(model)).extract_model(["query", "key", VALUE], ["output"])

    report, faulty = {}, None
    for name, m, f in (("as is", model, feeds), ("value exposed", exposed, feeds),
                       ("value from outside", outside, {**feeds, VALUE: ref[VALUE]})):
        out, layers = run_trt(m, {i.name: f[i.name] for i in m.graph.input})
        mha = [x for x in layers if "mha" in x["name"]]
        report[name] = {"error": error(out["output"], inner["output"]), "attention_kernels": [x["kernel"] for x in mha], "layers": layers}
        if name == "as is":
            faulty = out["output"]
        print(f"{name:20s} error {report[name]['error']:.4f}   attention kernel {', '.join(x['kernel'] for x in mha) or 'not fused'}")

    # What does the faulty engine return? Attention with the value buffer read in other orders
    p, v = ref["Softmax_output_0_DequantizeLinear_Output"].astype(np.float64), inner[VALUE_DQ].astype(np.float64)  # (8,400,400), (8,400,32)
    heads, n, d = v.shape
    # Every way to store (heads, tokens, channels) in one buffer, and every way to read it back. Equal orders give the
    # correct result. "as projected" is the buffer the value projection writes, (tokens, heads, channels).
    axes = "head token channel".split()
    tests = []
    for w in itertools.permutations(range(3)):
        buffer = v.transpose(w).ravel()
        for r in itertools.permutations(range(3)):
            if w != r:
                x = buffer.reshape([v.shape[i] for i in r]).transpose(np.argsort(r))
                y = (p @ x).transpose(1, 0, 2).reshape(n, heads * d)
                tests.append({"written_as": [axes[i] for i in w], "read_as": [axes[i] for i in r], "error_of_faulty_engine_against_this": error(faulty, y)})
    tests.sort(key=lambda t: t["error_of_faulty_engine_against_this"])
    for t in tests[:4]:
        print("value written as", t["written_as"], "read as", t["read_as"], f"-> faulty engine differs by {t['error_of_faulty_engine_against_this']:.4f}")
    scale = {t.name: float(numpy_helper.to_array(t).ravel()[0]) for t in model.graph.initializer if "scale" in t.name and "MatMul" not in t.name}
    cos = float((faulty.astype(np.float64) * inner["output"]).sum() / np.linalg.norm(faulty.astype(np.float64)) / np.linalg.norm(inner["output"].astype(np.float64)))
    print("faulty engine: cosine with ONNX Runtime", round(cos, 4), "norm ratio",
          round(float(np.linalg.norm(faulty.astype(np.float64)) / np.linalg.norm(inner["output"].astype(np.float64))), 4))
    (HERE / "result.json").write_text(json.dumps({
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "tensorrt": trt.__version__, "onnxruntime": ort.__version__,
        "gpu": torch.cuda.get_device_name(), "scales": scale, "engines": report, "cosine": cos, "memory_order_tests": tests}, indent=1) + "\n")


if __name__ == "__main__":
    main()
