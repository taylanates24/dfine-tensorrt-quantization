"""Compare what the Q/DQ model asks for with what the engine runs. Writes results/D2_layers.json.

Asked for (from the Q/DQ ONNX model): a node is expected in INT8 if every floating-point input that is not a bias comes
from a DequantizeLinear node, weights included. With Q/DQ on only some inputs it is listed as partly quantized.

Running (from the layer dump in results/layers/): the engine layers whose metadata names the ONNX node. For Conv,
MatMul and Gemm only layers that compute a product are looked at, because a node's name can also appear on a
neighbouring pointwise or copy layer. Fused attention is such a layer too (a kgen layer named _gemm_mha...). A product
runs in INT8 if it reads Int8 tensors only, or reads Int8 and its kernel name says i8 for the first operand (a fused
Add can bring in an extra FP16 tensor). MaxPool and Resize run in INT8 if they read Int8 only.

Add, Mul, LayerNormalization and TopK are listed apart ("pointwise"). TensorRT compiles them into generated layers
that dequantize, calculate and quantize inside, so their tensor types do not say how the node itself is calculated.

Layer shares leave out sync and NoOp layers, which run no kernel:
  int8_only   every floating-point or INT8 tensor of the layer is Int8
  int8_any    at least one is, for example an INT8 product with an FP16 output, or a Q or DQ conversion
"""

import argparse
import json
import re
from collections import Counter

import onnx

from common import LAYERS_DIR, RESULTS_DIR, ROOT
from layer_precision import INDEX_TYPES, layer_precision, tensor_type

LINEAR = ("Conv", "MatMul", "Gemm")
PRODUCT_LAYERS = ("CaskConvolution", "CaskDeconvolution", "CaskGemmMatrixMultiply", "gemm", "fusion", "Convolution", "MatrixMultiply")
POINTWISE = ("Add", "Mul", "LayerNormalization", "TopK")
CHECKED = (*LINEAR, "MaxPool", "Resize", *POINTWISE)


def expectations(path):
    """ONNX node -> op type, expected (full, partial or none)."""
    g = onnx.load(path).graph
    producer = {o: n for n in g.node for o in n.output}
    constant = {t.name for t in g.initializer} | {o for n in g.node if n.op_type == "Constant" for o in n.output}

    def origin(name):
        while name in producer and producer[name].op_type in ("Cast", "Identity"):
            name = producer[name].input[0]
        return "constant" if name in constant else producer[name].op_type if name in producer else "input"

    out = {}
    for n in g.node:
        if n.op_type not in CHECKED:
            continue
        k = {"Conv": 2, "MatMul": 2, "Gemm": 2, "Add": 2, "Mul": 2}.get(n.op_type, 1)
        kinds = [origin(t) for t in n.input[:k]]
        dq = [x == "DequantizeLinear" for x in kinds]
        # a constant operand of Add or Mul is never quantized and does not count
        need = [d for d, x in zip(dq, kinds) if x != "constant" or n.op_type in LINEAR]
        if any(dq):
            out[n.name] = (n.op_type, "full" if all(need) else "partial")
        elif n.op_type in LINEAR:
            out[n.name] = (n.op_type, "none")
    return out


def onnx_names(layer):
    return re.findall(r"\[ONNX Layer: ([^\]]+)\]", layer.get("Metadata") or "")


def reads(layer):
    return sorted({tensor_type(t) for t in layer["Inputs"]} - set(INDEX_TYPES))


def is_product(layer):
    return layer["LayerType"] in PRODUCT_LAYERS or layer["Name"].startswith("_gemm_mha")


def runs_int8(layer):
    r = reads(layer)
    return r == ["Int8"] or (is_product(layer) and "Int8" in r and bool(re.search(r"_i8", layer.get("TacticName") or "")))


def short(layer):
    return {"layer": layer["Name"][:160], "type": layer["LayerType"], "reads": reads(layer),
            "writes": sorted({tensor_type(t) for t in layer["Outputs"]}), "kernel": (layer.get("TacticName") or "")[:80]}


def analyze(row, expected):
    dump = json.loads((LAYERS_DIR / f"{row['run_id']}.json").read_text())
    layers = [x for x in dump["Layers"] if layer_precision(x) not in ("sync", "noop")]
    by_node = {}
    for x in layers:
        for n in onnx_names(x):
            by_node.setdefault(n, []).append(x)
    table, pointwise, other, missing = Counter(), Counter(), [], []
    for name, (op, want) in expected.items():
        hits = by_node.get(name, [])
        if op in LINEAR:
            hits = [x for x in hits if is_product(x)]
        if not hits:
            got = "not found"
        elif any(runs_int8(x) for x in hits):
            got = "INT8"
        else:
            got = "mixed input" if any("Int8" in reads(x) for x in hits) else "+".join(sorted({t for x in hits for t in reads(x)}))
        if op in POINTWISE:
            pointwise[f"{op}|{want}|reads {'+'.join(sorted({t for x in hits for t in reads(x)})) or 'nothing found'}"] += 1
            continue
        table[f"{op}|{want}|{got}"] += 1
        if want == "full" and got != "INT8":
            (missing if got == "not found" else other).append({"node": name, "op": op, "runs_in": got, "layers": [short(x) for x in hits[:3]]})
    classes = Counter(layer_precision(x) for x in layers)
    products = [x for x in layers if is_product(x)]
    total = len(layers)
    return {
        "run_id": row["run_id"], "calib_method": row["calib_method"], "calib_images": row["calib_images"],
        "kernel_layers": total, "classes": dict(classes.most_common()),
        "int8_only_share": classes["Int8"] / total,
        "int8_any_share": sum(v for k, v in classes.items() if "Int8" in k) / total,
        "product_layers": len(products), "product_layers_int8": sum(map(runs_int8, products)),
        "product_layers_not_int8": [short(x) for x in products if not runs_int8(x)],
        "nodes": dict(sorted(table.items())), "pointwise_nodes": dict(sorted(pointwise.items())),
        "expected_int8_but_other": other, "expected_int8_not_found": missing,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", default="D2")
    args = p.parse_args()
    out = []
    for line in open(RESULTS_DIR / f"{args.experiment}.jsonl"):
        r = json.loads(line)
        if "_trt-build_" in r["run_id"] and r["status"] == "valid":
            model = ROOT / "engines" / "D2_onnx" / f"dfine-m_int8_{r['calib_method']}-n{r['calib_images']}.onnx"
            out.append(analyze(r, expectations(str(model))))
    path = RESULTS_DIR / f"{args.experiment}_layers.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(path, len(out), "engines")


if __name__ == "__main__":
    main()
