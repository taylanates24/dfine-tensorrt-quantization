"""Compare the FP32 node lists of the two AutoCast runs, real images and random input.

Many listed nodes only handle integers, e.g. shape arithmetic, where "FP32" means no more than "left alone".
float_tensors marks the nodes that read or write a floating-point tensor, the ones where the choice matters.
"""

import argparse
import json

import onnx

from common import RESULTS_DIR, now

FLOATS = {onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", default="engines/dfine-m_fp32.onnx")
    p.add_argument("--experiment", required=True)
    args = p.parse_args()

    g = onnx.shape_inference.infer_shapes(onnx.load(args.onnx), strict_mode=True).graph
    types = {v.name: v.type.tensor_type.elem_type for v in [*g.input, *g.output, *g.value_info]}
    types |= {i.name: i.data_type for i in g.initializer}
    known = {n.name: any(types.get(t) in FLOATS for t in [*n.input, *n.output] if t) for n in g.node}

    runs = {k: json.loads((RESULTS_DIR / f"{f}_{args.experiment}.json").read_text())
            for k, f in (("real", "autocast"), ("random", "autocast_random"))}
    if runs["real"]["settings"] != runs["random"]["settings"]:
        raise SystemExit("the two runs used different settings")
    nodes = {k: {n["node"]: n for n in r["fp32_nodes"]} for k, r in runs.items()}
    for name in {**nodes["real"], **nodes["random"]}:
        if name not in known:
            raise SystemExit(f"{name} is not in {args.onnx}")
    only = lambda a, b: [nodes[a][n] for n in nodes[a] if n not in nodes[b]]
    result = {
        "date": now().isoformat(timespec="seconds"),
        "same_lists": set(nodes["real"]) == set(nodes["random"]),
        "nodes_total": runs["real"]["nodes_total"],
        "fp32_nodes": {k: len(v) for k, v in nodes.items()},
        "fp32_nodes_with_float_tensors": {k: sum(known[n] for n in v) for k, v in nodes.items()},
        "only_with_real_images": only("real", "random"),
        "only_with_random_input": only("random", "real"),
        "real_fp32_nodes_with_float_tensors": [v for n, v in nodes["real"].items() if known[n]],
    }
    path = RESULTS_DIR / f"autocast_compare_{args.experiment}.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
