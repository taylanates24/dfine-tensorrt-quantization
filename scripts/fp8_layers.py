"""Which precision the layers of the FP8 phase's engines really run in.

For every engine (build 1 of a configuration, or any build given) the layer dump in results/layers/<run_id>.json gives

  summary     layers per tensor-type class, as layer_precision.summarize writes it for every build row (a layer that reads
              FP8 and writes FP16 is "FP8+Half")
  compute     for every layer that has a kernel with weights or a matrix product: the class of its kernel, from the
              kernel name (e4m3 = FP8, "int8"/"imma" = INT8) or, for TensorRT's generated kernels, from the types of its
              input, output and constant tensors
  nodes       for every ONNX node that has a Q/DQ pair in the engine's Q/DQ model (fp8_mix record), the layers whose
              metadata or name holds the node and the class of the first compute layer among them. The intended
              kind is the node's own (FP8 or INT8). A Conv, MatMul or Gemm whose layer is not an FP8 or INT8 kernel, or
              that is in no layer (folded into another), is listed. An Add, Mul or other pointwise node has no kernel of
              its own: it is counted as "pointwise".

Reads the layer dumps only; no GPU. Writes results/FP8_layer_precision.json.
"""

import argparse
import json
import re
from collections import Counter

import onnx

from common import LAYERS_DIR, RESULTS_DIR, ROOT, now

COMPUTE_TYPES = {"CaskConvolution", "correlation", "gemm", "CaskGemmConvolution", "CaskDeconvolution", "fusion", "mha", "CaskGemm",
                 "MatrixMultiply", "FullyConnected", "Convolution"}
MATMUL_OPS = ("Conv", "MatMul", "Gemm")


def is_compute(layer):
    """A layer with a convolution or matrix product: TensorRT's kernel types, and the generated fused MHA kernel (_gemm_mha_v2)."""
    return layer["LayerType"] in COMPUTE_TYPES or "mha" in layer["Name"].lower()


def node_names(layer):
    found = re.findall(r"\[ONNX Layer: ([^\]]+)\]", layer.get("Metadata") or "")
    if found:
        return found
    return [re.sub(r"_myl\d+_\d+$", "", part) for part in layer["Name"].split(" + ")]


def types_of(layer):
    out = set()
    for t in layer.get("Inputs", []) + layer.get("Outputs", []) + layer.get("Constants", []):
        d = t.get("Datatype") or t.get("Format/Datatype") or ""
        if d and d not in ("Int64", "Int32", "Bool", "UInt8"):
            out.add(d)
    for key in ("Weights", "Bias"):
        if isinstance(layer.get(key), dict) and layer[key].get("Type"):
            out.add(layer[key]["Type"])
    return out


def kernel_class(layer):
    tactic = (layer.get("TacticName") or "").lower()
    types = types_of(layer)
    if "e4m3" in tactic or "FP8" in types:
        return "FP8"
    if "int8" in tactic or "imma" in tactic or "i8" in re.split(r"[_\d]", tactic) or "Int8" in types:
        return "INT8"
    if "Half" in types:
        return "Half"
    if "Float" in types:
        return "Float"
    return "other"


def analyze(run_id, record):
    """record: the fp8_mix record of the engine's Q/DQ model, or None for a reference engine (no node mapping)."""
    info = json.loads((LAYERS_DIR / f"{run_id}.json").read_text())
    layers = info["Layers"]
    ops = {n.name: n.op_type for n in onnx.load(str(ROOT / record["output"]), load_external_data=False).graph.node} if record else {}
    record = record or {"fp8_node_names": [], "int8_node_names": []}
    by_node = {}
    for layer in layers:
        for name in node_names(layer):
            by_node.setdefault(name, []).append(layer)
    intended = {**{n: "FP8" for n in record["fp8_node_names"]}, **{n: "INT8" for n in record["int8_node_names"]}}
    compute = Counter(kernel_class(layer) for layer in layers if is_compute(layer))
    mha = Counter(kernel_class(layer) for layer in layers if "mha" in layer["Name"].lower())
    table, missed = Counter(), []
    for name, kind in sorted(intended.items()):
        op = ops.get(name)
        if op not in MATMUL_OPS:
            table[(kind, "pointwise or other op", "-")] += 1
            continue
        host = [layer for layer in by_node.get(name, []) if is_compute(layer)]
        if not host:
            actual = "no compute layer of its own"
            host_names = [layer["Name"] for layer in by_node.get(name, [])]
        else:
            actual = kernel_class(host[0])
            host_names = [host[0]["Name"]]
        table[(kind, f"{op}", actual)] += 1
        if actual != kind:
            missed.append({"node": name, "op": op, "intended": kind, "actual": actual, "layers": host_names[:2],
                           "tactic": (host[0].get("TacticName") if host else None)})
    return {
        "build_run_id": run_id, "layers": len(layers), "summary": info["summary"],
        "compute_layers_by_kernel_class": dict(compute), "fused_mha_layers_by_class": dict(mha),
        "fused_mha_layers": [{"name": layer["Name"], "inputs": [t.get("Datatype") for t in layer.get("Inputs", [])],
                              "outputs": [t.get("Datatype") for t in layer.get("Outputs", [])],
                              "onnx_nodes": [n for n in node_names(layer) if n.startswith("/model")]}
                             for layer in layers if "mha" in layer["Name"].lower()],
        "intended_vs_actual": [{"intended": k, "op": o, "actual": a, "nodes": n} for (k, o, a), n in sorted(table.items())],
        "intended_but_not_that_kernel": missed,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="*", default=[], help="config names as in results/FP8_mix_<name>.json")
    p.add_argument("--refs", nargs="*", default=[], help="reference engines, name=build_run_id (no node mapping)")
    p.add_argument("--index", type=int, default=1)
    p.add_argument("--out", default="FP8_layer_precision.json")
    args = p.parse_args()
    rows = [json.loads(x) for x in open(RESULTS_DIR / "FP8.jsonl")]
    out = []
    for name in args.configs:
        record = json.loads((RESULTS_DIR / f"FP8_mix_{name}.json").read_text())
        ids = [r["run_id"] for r in rows if "_trt-build_" in r["run_id"] and r["status"] == "valid"
               and f"tf32-on-{name}-b{args.index}_trt-build_" in r["run_id"]]
        if not ids:
            print(name, "no valid build", args.index)
            continue
        result = analyze(ids[-1], record) | {"config": name}
        out.append(result)
        print(name, ids[-1], result["summary"]["layers"], result["compute_layers_by_kernel_class"], "fused MHA:", result["fused_mha_layers_by_class"])
        for row in result["intended_vs_actual"]:
            print("   ", row)
        for m in result["intended_but_not_that_kernel"][:6]:
            print("    missed:", m)
    for ref in args.refs:
        name, run_id = ref.split("=", 1)
        result = analyze(run_id, None) | {"config": name}
        out.append(result)
        print(name, run_id, result["summary"]["layers"], result["compute_layers_by_kernel_class"], "fused MHA:", result["fused_mha_layers_by_class"])
    (RESULTS_DIR / args.out).write_text(json.dumps({"date": now().isoformat(timespec="seconds"), "engines": out}, indent=1) + "\n")


if __name__ == "__main__":
    main()
