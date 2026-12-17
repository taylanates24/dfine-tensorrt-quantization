"""Make a Q/DQ variant without calibrating again: take Q/DQ away from some nodes of an existing D2 model.

ModelOpt calibrates every tensor on its own, so leaving a node out (nodes_to_exclude) does not change the other scales.
The same rule as in ModelOpt is applied: a Q/DQ pair stays if any node that is still quantized reads it, and then every
reader of the tensor gets the quantized value, except nodes with weights that are not quantized themselves. --check compares the result with a model ModelOpt made itself.

Writes engines/D2_onnx/dfine-m_int8_<tag>.onnx and results/<experiment>_quantize_<tag>.json.
"""

import argparse
import hashlib
import json
import re

import numpy as np
import onnx
from onnx import numpy_helper

from common import RESULTS_DIR, ROOT, now, repo_commit

WEIGHTED = ("Conv", "Gemm", "MatMul")
OUT_DIR = ROOT / "engines" / "D2_onnx"


def derive(model, keep):
    """keep: names of the nodes that stay quantized."""
    g = model.graph
    prod = {o: n for n in g.node for o in n.output}
    readers = {}
    for n in g.node:
        for t in n.input:
            readers.setdefault(t, []).append(n)
    removed = 0
    for d in [n for n in g.node if n.op_type == "DequantizeLinear"]:
        used = any(r.name in keep for r in readers.get(d.output[0], []))
        source = prod[d.input[0]].input[0]
        for r in readers.get(d.output[0], []):
            if used and (r.name in keep or r.op_type not in WEIGHTED):
                continue
            for i, t in enumerate(r.input):
                if t == d.output[0]:
                    r.input[i] = source
        removed += not used
    outputs = {o.name for o in g.output}
    while True:  # drop nodes nobody reads any more
        used = {t for n in g.node for t in n.input} | outputs
        dead = [n for n in g.node if not used.intersection(n.output)]
        if not dead:
            break
        for n in dead:
            g.node.remove(n)
    used = {t for n in g.node for t in n.input}
    for x in [x for x in g.initializer if x.name not in used]:
        g.initializer.remove(x)
    return removed


def pairs(model):
    """Tensor -> scale of every QuantizeLinear, and the inputs of every other node."""
    init = {t.name: t for t in model.graph.initializer}
    q = {n.input[0]: numpy_helper.to_array(init[n.input[1]]) for n in model.graph.node if n.op_type == "QuantizeLinear"}
    wiring = {n.name: [re.sub(r"_DequantizeLinear_Output$", " (DQ)", t) for t in n.input] for n in model.graph.node
              if n.op_type not in ("QuantizeLinear", "DequantizeLinear", "Constant")}
    return q, wiring


def compare(a, b):
    (qa, wa), (qb, wb) = pairs(a), pairs(b)
    both = set(qa) & set(qb)
    other = [t for t in both if not np.array_equal(qa[t], qb[t])]
    return {"quantized_tensors": [len(qa), len(qb)], "only_in_first": sorted(set(qa) - both)[:10],
            "only_in_second": sorted(set(qb) - both)[:10], "different_scales": len(other), "examples": other[:5],
            "nodes_with_other_inputs": [k for k in wa if k in wb and wa[k] != wb[k]][:10]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, help="quantization record in results/, e.g. D2_quantize_entropy-n500.json")
    p.add_argument("--strip", nargs="+", required=True, help="patterns of the nodes that lose their Q/DQ (re.match)")
    p.add_argument("--tag")
    p.add_argument("--experiment", default="D2_kademeli")
    p.add_argument("--check", help="compare with this quantization record's model and write nothing")
    args = p.parse_args()
    base = json.loads((RESULTS_DIR / args.base).read_text())
    selected = list(dict.fromkeys(base["nodes_selected_names"]))
    gone = [n for n in selected if any(re.match(s, n) for s in args.strip)]
    if not gone:
        raise SystemExit("no quantized node matches")
    keep = set(selected) - set(gone)
    model = onnx.load(str(ROOT / base["output"]))
    removed = derive(model, keep)
    if args.check:
        other = json.loads((RESULTS_DIR / args.check).read_text())
        result = compare(model, onnx.load(str(ROOT / other["output"])))
        result["same_selected_nodes"] = keep == set(other["nodes_selected_names"])
        return print(json.dumps(result, indent=1))
    out = OUT_DIR / f"dfine-m_int8_{args.tag}.onnx"
    onnx.save(model, str(out))
    onnx.checker.check_model(str(out))
    record = {
        "date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "derived_from": args.base,
        "base_sha256": base["output_sha256"], "stripped_patterns": args.strip, "nodes_without_qdq": gone,
        "qdq_pairs_removed": removed, "output": str(out.relative_to(ROOT)),
        "output_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "calib_method": base["calib_method"], "calib_images": base["calib_images"], "seed": base["seed"],
        "image_list": base["image_list"],
        "settings": f"{args.base} without Q/DQ on {args.strip}, scales not calibrated again",
        "nodes_selected": len(keep), "nodes_selected_names": [n for n in selected if n in keep],
        "qdq_pairs": {"all": sum(n.op_type == "QuantizeLinear" for n in model.graph.node)},
    }
    path = RESULTS_DIR / f"{args.experiment}_quantize_{args.tag}.json"
    path.write_text(json.dumps(record, indent=1) + "\n")
    print(path, "nodes", len(selected), "->", len(keep), "pairs removed", removed, "without Q/DQ:", gone[:12])


if __name__ == "__main__":
    main()
