"""Standalone reproducer: TensorRT 11.5 returns a wrong result for a fused multi-head attention (MatMul-Softmax-MatMul)
when an operand reaches it through a Transpose inside the network. Default case: an explicitly quantized (INT8 Q/DQ)
self-attention whose value tensor is Reshape + Transpose of a projection; TensorRT 10.16.1 returns the right result for
the same model. --qdq none --value-source input is a 5-node plain FP16 attention that is wrong in TensorRT 11.5 as well.

    python nv_mha_repro.py                         default case: 400 tokens, 8 heads of 32, batch 1, all Q/DQ
    python nv_mha_repro.py --tokens 2040 --builds 3 --opt-level 5 --qdq all --json out.json

The network (23 ONNX nodes for --qdq all, FP16 tensors, opset 19) is one multi-head self-attention in the
sequence-first layout of torch.nn.MultiheadAttention:
    value_in [N, B, C] -Q/DQ-> MatMul(W_v, per-channel Q/DQ) -> Add(bias) -> Reshape [N, B*H, D] -> Transpose [B*H, N, D] -Q/DQ-> V
    query [B*H, N, D] -Q/DQ-> ; key [B*H, D, N] -Q/DQ-> ; MatMul -> Softmax -Q/DQ-> P
    MatMul(P, V) -> Transpose [N, B*H, D] -> Reshape [N, B, C] -Q/DQ-> output
All weights and inputs are random (numpy, fixed --seed). Every Q/DQ scale is max(|x|)/127 of the tensor it quantizes on
these inputs (per output channel for W_v), zero points are 0.

--qdq chooses which Q/DQ pairs exist:
    all     every pair above (the faulty case)
    attn    query, key, softmax output and V, but no Q/DQ on the value projection (value_in and W_v stay FP16)
    vproj   only the value projection (value_in and W_v); the attention MatMuls are FP16
    qk      only query and key
    noattn  every pair except the ones on the inputs of the two attention MatMuls (the workaround in the full model)
    none    no Q/DQ at all (plain FP16)

The script builds --builds engines, each with a new builder and an empty timing cache, runs each once on the same inputs,
and compares the output with ONNX Runtime (CPU, graph optimizations off) and with a NumPy float64 evaluation of the same
Q/DQ graph. Error = ||a - b|| / ||b||. It prints the TensorRT layers whose name contains "mha" with their kernel
(tactic) names, and, for information, how close the TensorRT output is to the attention computed with V written as
(B*H, N, D) and read back as (N, B*H, D). For a wrong engine it also lists the closest of every single wrong reading of
V or K (stored in one axis order, read in another).

Needs: tensorrt, onnx, onnxruntime, numpy, cuda-python (see requirements.txt).
"""

import argparse
import json
import platform
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F16 = TensorProto.FLOAT16


def q(x, s):
    """Quantize-dequantize in float64, round half to even, zero point 0, int8 range."""
    return np.clip(np.round(x / s), -128, 127) * s


def misread(x, write, read):
    """x stored in axis order `write` and read back as if it were stored in axis order `read`."""
    buffer = x.transpose(write).ravel()
    return buffer.reshape([x.shape[i] for i in read]).transpose(np.argsort(read))


def make_case(a):
    """Random inputs and weights, the Q/DQ scales, and the float64 NumPy reference.

    value source: proj   value_in [N, B, C] -> MatMul(W_v) -> Add -> Reshape [N, BH, D] -> Transpose [BH, N, D]
                  input  V is the network input `value` [BH, N, D]
    key source:   input  K is the network input `key` [BH, D, N]
                  input_t  network input `key_t` [BH, N, D] -> Transpose [BH, D, N]
                  proj   key_in [N, B, C] -> MatMul(W_k) -> Add -> Reshape [N, BH, D] -> Transpose [BH, D, N]
    """
    rng = np.random.default_rng(a.seed)
    n, b, h, d = a.tokens, a.batch, a.heads, a.head_dim
    c, bh = h * d, b * h
    f16 = lambda x: x.astype(np.float16)
    T = {}  # every random tensor, drawn in a fixed order so that the same seed gives the same values in every case
    T["value_in"] = f16(rng.normal(0, a.value_std, (n, b, c)))
    T["query"] = f16(rng.normal(0, a.query_std, (bh, n, d)))
    T["key"] = f16(rng.normal(0, a.key_std, (bh, d, n)))
    T["W_v"] = f16(rng.normal(0, a.weight_std, (c, c)))
    T["b_v"] = f16(rng.normal(0, 0.05, (c,)))
    T["key_in"] = f16(rng.normal(0, a.value_std, (n, b, c)))
    T["W_k"] = f16(rng.normal(0, a.key_std / a.value_std / np.sqrt(c), (c, c)))
    T["b_k"] = f16(rng.normal(0, 0.05, (c,)))
    T["value"] = f16(rng.normal(0, a.value_std * a.weight_std * np.sqrt(c), (bh, n, d)))
    T["key_t"] = np.ascontiguousarray(T["key"].transpose(0, 2, 1))
    m = lambda x: float(np.abs(x).max()) / 127
    sw = (np.abs(T["W_v"].astype(np.float64)).max(0) / 127).astype(np.float16)
    f = lambda k: T[k].astype(np.float64)

    def forward(qdq, v_misread=None, k_misread=None):
        """The Q/DQ graph in float64. v_misread / k_misread = (write, read) axis orders: the tensor is stored in one order
        and read back in another, to test which wrong reading the TensorRT output matches."""
        on = lambda k: k in qdq
        if a.value_source == "proj":
            x, wq = f("value_in"), f("W_v")
            if on("vin"):
                x = q(x, S["vin"])
            if on("w"):
                wq = q(wq, sw.astype(np.float64))
            v = (x @ wq + f("b_v")).reshape(n, bh, d).transpose(1, 0, 2)
        else:
            v = f("value")
        if on("v"):
            v = q(v, S["v"])
        if v_misread:
            v = misread(v, *v_misread)
        if a.key_source == "proj":
            kk = (f("key_in") @ f("W_k") + f("b_k")).reshape(n, bh, d).transpose(1, 2, 0)
        else:
            kk = f("key")
        qq = f("query")
        if on("q"):
            qq = q(qq, S["q"])
        if on("k"):
            kk = q(kk, S["k"])
        if k_misread:
            kk = misread(kk, *k_misread)
        s = qq @ kk
        p = np.exp(s - s.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        if on("p"):
            p = q(p, S["p"])
        o = (p @ v).transpose(1, 0, 2).reshape(n, b, c)
        if on("out"):
            o = q(o, S["out"])
        return o, p, v, kk

    # scales from the tensors without any Q/DQ, as max calibration would set them
    S = {"vin": m(T["value_in"]), "q": m(T["query"])}
    o0, p0, v0, k0 = forward(set())
    S.update(v=m(v0), p=m(p0), k=m(k0), out=m(o0))
    S = {k: float(np.float16(v)) for k, v in S.items()}
    feeds = {"query": T["query"]}
    feeds |= {"value_in": T["value_in"]} if a.value_source == "proj" else {"value": T["value"]}
    feeds |= {"proj": {"key_in": T["key_in"]}, "input": {"key": T["key"]}, "input_t": {"key_t": T["key_t"]}}[a.key_source]
    return feeds, T, sw, S, forward


PAIRS = {
    "all": {"vin", "w", "v", "q", "k", "p", "out"},
    "attn": {"v", "q", "k", "p", "out"},
    "vproj": {"vin", "w"},
    "qk": {"q", "k"},
    "noattn": {"vin", "w", "out"},
    "none": set(),
}


def make_onnx(a, feeds, T, sw, S, qdq):
    n, b, h, d = a.tokens, a.batch, a.heads, a.head_dim
    c, bh = h * d, b * h
    nodes, inits = [], []

    def const(name, arr):
        inits.append(numpy_helper.from_array(arr, name))
        return name

    zp = const("zero_point", np.array(0, np.int8))

    def qdq_pair(x, key, scale=None, axis=None):
        if key not in qdq:
            return x
        s = const(f"{key}_scale", np.array(S[key], np.float16) if scale is None else scale)
        z = zp if axis is None else const(f"{key}_zero_point", np.zeros(scale.shape, np.int8))
        kw = {} if axis is None else {"axis": axis}
        nodes.append(helper.make_node("QuantizeLinear", [x, s, z], [f"{key}_q"], name=f"{key}_QuantizeLinear", **kw))
        nodes.append(helper.make_node("DequantizeLinear", [f"{key}_q", s, z], [f"{key}_dq"], name=f"{key}_DequantizeLinear", **kw))
        return f"{key}_dq"

    def projection(x, w, bias, tag, perm):
        nodes.extend([helper.make_node("MatMul", [x, w], [f"{tag}_proj"], name=f"MatMul_{tag}proj"),
                      helper.make_node("Add", [const(f"b_{tag}", T[f"b_{tag}"]), f"{tag}_proj"], [f"{tag}_bias"], name=f"Add_{tag}proj"),
                      helper.make_node("Reshape", [f"{tag}_bias", const(f"shape_{tag}_heads", np.array([n, bh, d], np.int64))],
                                       [f"{tag}_heads"], name=f"Reshape_{tag}heads"),
                      helper.make_node("Transpose", [f"{tag}_heads"], [f"{tag}_t"], name=f"Transpose_{tag}", perm=perm)])
        return f"{tag}_t"

    if a.value_source == "proj":
        vin = qdq_pair("value_in", "vin")
        wt = qdq_pair(const("W_v", T["W_v"]), "w", scale=sw, axis=1)
        v = qdq_pair(projection(vin, wt, "b_v", "v", [1, 0, 2]), "v")
    else:
        v = qdq_pair("value", "v")
    if a.key_source == "proj":
        k = projection("key_in", const("W_k", T["W_k"]), "b_k", "k", [1, 2, 0])
    elif a.key_source == "input_t":
        nodes.append(helper.make_node("Transpose", ["key_t"], ["key_tt"], name="Transpose_key", perm=[0, 2, 1]))
        k = "key_tt"
    else:
        k = "key"
    qq, kk = qdq_pair("query", "q"), qdq_pair(k, "k")
    nodes += [helper.make_node("MatMul", [qq, kk], ["scores"], name="MatMul_qk"),
              helper.make_node("Softmax", ["scores"], ["probs"], name="Softmax", axis=-1)]
    p = qdq_pair("probs", "p")
    nodes += [helper.make_node("MatMul", [p, v], ["context"], name="MatMul_pv"),
              helper.make_node("Transpose", ["context"], ["context_t"], name="Transpose_out", perm=[1, 0, 2]),
              helper.make_node("Reshape", ["context_t", const("shape_out", np.array([n, b, c], np.int64))], ["attn"], name="Reshape_out")]
    qdq_pair("attn", "out")
    nodes[-1].output[0] = "output"  # the output DequantizeLinear, or Reshape_out without output Q/DQ
    used = {t for x in nodes for t in x.input}
    graph = helper.make_graph(
        nodes, "int8_self_attention",
        [helper.make_tensor_value_info(k, F16, list(v.shape)) for k, v in feeds.items()],
        [helper.make_tensor_value_info("output", F16, [n, b, c])], [i for i in inits if i.name in used])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)], producer_name="nv_mha_repro")
    model.ir_version = 9
    onnx.checker.check_model(model, full_check=True)
    return model


def run_ort(model, feeds):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
    return s.run(["output"], feeds)[0]


def check(err):
    if isinstance(err, tuple):
        err, *rest = err
        if int(err) != 0:
            raise RuntimeError(f"CUDA error {err}")
        return rest[0] if len(rest) == 1 else rest
    return None


def run_trt(model, feeds, opt_level):
    import tensorrt as trt
    try:
        from cuda.bindings import runtime as cudart
    except ImportError:
        from cuda import cudart

    log = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(log)
    flag = getattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED", None)
    try:
        network = builder.create_network(1 << int(flag)) if flag is not None else builder.create_network()
    except Exception:
        network = builder.create_network()
    parser = trt.OnnxParser(network, log)
    if not parser.parse(model.SerializeToString()):
        raise SystemExit("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.builder_optimization_level = opt_level
    config.set_timing_cache(config.create_timing_cache(b""), ignore_mismatch=False)  # empty: no timings from other builds
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise SystemExit("build failed")
    engine = trt.Runtime(log).deserialize_cuda_engine(bytes(plan))
    ctx = engine.create_execution_context()
    stream = check(cudart.cudaStreamCreate())
    host, dev = {}, {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = tuple(engine.get_tensor_shape(name))
        host[name] = np.ascontiguousarray(feeds[name]) if name in feeds else np.empty(shape, np.float16)
        dev[name] = check(cudart.cudaMalloc(host[name].nbytes))
        ctx.set_tensor_address(name, int(dev[name]))
        if name in feeds:
            check(cudart.cudaMemcpy(dev[name], host[name].ctypes.data, host[name].nbytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice))
    if not ctx.execute_async_v3(int(stream)):
        raise RuntimeError("execute_async_v3 failed")
    check(cudart.cudaStreamSynchronize(stream))
    out = host["output"]
    check(cudart.cudaMemcpy(out.ctypes.data, dev["output"], out.nbytes, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost))
    for p in dev.values():
        check(cudart.cudaFree(p))
    check(cudart.cudaStreamDestroy(stream))
    layers = json.loads(engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))["Layers"]
    mha = [{"name": x["Name"], "kernel": x.get("TacticName", ""),
            "inputs": [[t["Name"], t.get("Datatype"), t.get("Dimensions"), t.get("Format")] for t in x.get("Inputs", [])]}
           for x in layers if "mha" in (x["Name"] + x.get("TacticName", "")).lower()]
    kernels = [x.get("TacticName") or x["Name"] for x in layers if x["LayerType"] not in ("signal", "wait", "NoOp")]
    return out, mha, kernels, trt.__version__


def environment():
    try:
        from cuda.bindings import runtime as cudart
    except ImportError:
        from cuda import cudart
    props = check(cudart.cudaGetDeviceProperties(0))
    name = props.name.decode() if isinstance(props.name, bytes) else str(props.name)
    return {"gpu": name.split("\x00")[0], "compute_capability": f"{props.major}.{props.minor}",
            "cuda_runtime": check(cudart.cudaRuntimeGetVersion()), "cuda_driver_api": check(cudart.cudaDriverGetVersion()),
            "platform": platform.platform()}


def rel(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tokens", type=int, default=400)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=32)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--qdq", choices=PAIRS, default="all")
    p.add_argument("--value-source", choices=["proj", "input"], default="proj")
    p.add_argument("--key-source", choices=["input", "input_t", "proj"], default="input")
    p.add_argument("--builds", type=int, default=1)
    p.add_argument("--opt-level", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--value-std", type=float, default=1.5)
    p.add_argument("--query-std", type=float, default=0.8)
    p.add_argument("--key-std", type=float, default=4.0)
    p.add_argument("--weight-std", type=float, default=0.06)
    p.add_argument("--threshold", type=float, default=0.2, help="an engine counts as wrong above this error against NumPy")
    p.add_argument("--save-onnx", help="write the ONNX model here")
    p.add_argument("--json", help="append one JSON line with every number here")
    a = p.parse_args()

    feeds, T, sw, S, forward = make_case(a)
    qdq = PAIRS[a.qdq]
    model = make_onnx(a, feeds, T, sw, S, qdq)
    if a.save_onnx:
        onnx.save(model, a.save_onnx)
    ref = forward(qdq)[0]
    ort_out = run_ort(model, feeds)
    # the attention with V written as (B*H, N, D) and read back as (N, B*H, D), for information
    mixed = forward(qdq, v_misread=((0, 1, 2), (1, 0, 2)))[0]
    import itertools

    orders = [(w_, r_) for w_ in itertools.permutations(range(3)) for r_ in itertools.permutations(range(3)) if w_ != r_]
    misreads = [(f"{t} written {w_} read {r_}", forward(qdq, **{f"{t}_misread": (w_, r_)})[0]) for t in ("v", "k") for w_, r_ in orders]
    print(f"TensorRT case: tokens {a.tokens}, heads {a.heads}, head dim {a.head_dim}, batch {a.batch}, Q/DQ '{a.qdq}', "
          f"value {a.value_source}, key {a.key_source} "
          f"({len(model.graph.node)} ONNX nodes), builder optimization level {a.opt_level}, seed {a.seed}")
    print(f"ONNX Runtime vs NumPy: {rel(ort_out, ref):.4f}")
    builds = []
    for i in range(a.builds):
        out, mha, kernels, version = run_trt(model, feeds, a.opt_level)
        e = {"build": i + 1, "error_vs_numpy": rel(out, ref), "error_vs_onnxruntime": rel(out, ort_out),
             "error_vs_mixed_layout": rel(out, mixed), "mha_layers": mha, "kernels": kernels}
        e["wrong"] = e["error_vs_numpy"] > a.threshold
        if e["wrong"]:  # which single wrong reading of V or K (axis orders of the stored tensor) the output is closest to
            e["closest_misread"] = sorted(((rel(out, m), k) for k, m in misreads))[:3]
        builds.append(e)
        print(f"build {i + 1}: error vs NumPy {e['error_vs_numpy']:.4f}, vs ONNX Runtime {e['error_vs_onnxruntime']:.4f}, "
              f"vs mixed-layout attention {e['error_vs_mixed_layout']:.4f}  {'WRONG' if e['wrong'] else 'ok'}  "
              f"fused attention kernel: {', '.join(x['kernel'] for x in mha) or 'none'}")
        if e["wrong"]:
            print("   closest wrong reading:", "; ".join(f"{k}: {x:.4f}" for x, k in e["closest_misread"]))
    if a.json:
        import onnxruntime

        row = {"args": vars(a), "tensorrt": version, "onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__,
               "numpy": np.__version__, "python": platform.python_version(), "onnx_nodes": len(model.graph.node),
               "scales": S, "onnxruntime_vs_numpy": rel(ort_out, ref), "builds": builds,
               "wrong_builds": sum(e["wrong"] for e in builds), "environment": environment()}
        with open(a.json, "a") as f:
            f.write(json.dumps(row) + "\n")
    sys.exit(0)


if __name__ == "__main__":
    main()
