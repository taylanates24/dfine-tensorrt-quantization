"""Tensor by tensor comparison of one Q/DQ model in TensorRT and ONNX Runtime, with Polygraphy. Diagnosis only.

  graph     print the nodes whose name matches --match, with inputs and outputs, in graph order
  segment   cut the part of the model between --inputs and --outputs, build it alone, and feed it ONNX Runtime's values
            at the cut. Nothing inside the segment is exposed, so TensorRT fuses it freely, and an error upstream
            cannot reach it. --expose adds tensors inside the segment as outputs, for the fine search
  segments  the same for every segment of a JSON list [{"name", "inputs", "outputs", "expose", "strip", "fp32_scales"}]
            strip: patterns of nodes that lose their Q/DQ, fp32_scales: true for Q/DQ in FP32

Both runtimes get the same inputs. Error of a tensor: rel_l2 = ||trt - ort|| / ||ort|| over all images together, and
the largest absolute difference. ONNX Runtime runs with graph optimizations off. TensorRT uses the builder settings of
build_trt.py (TF32 on, the rest default). Appends one line per segment to results/D2_teshis_layers.jsonl, with the
engine's layers that compute the segment's outputs.
"""

import argparse
import json
import os
import re
import sysconfig

import numpy as np
import onnx
from onnx.utils import Extractor
from PIL import Image

from common import COCO_DIR, RESULTS_DIR, now
from layer_precision import layer_precision
from selection import pick

# Polygraphy looks for libcudart.so only here. This is the copy torch uses.
os.environ["LD_LIBRARY_PATH"] = sysconfig.get_paths()["purelib"] + "/nvidia/cu13/lib:" + os.environ.get("LD_LIBRARY_PATH", "")

OUT = RESULTS_DIR / "D2_teshis_layers.jsonl"
HALF, FLOAT = onnx.TensorProto.FLOAT16, onnx.TensorProto.FLOAT


def load(path):
    return onnx.shape_inference.infer_shapes(onnx.load(path))


def add_outputs(model, names):
    """Copy of the model with extra outputs."""
    m = onnx.ModelProto()
    m.CopyFrom(model)
    have = {o.name for o in m.graph.output}
    info = {v.name: v for v in m.graph.value_info}
    m.graph.output.extend(info[n] for n in names if n not in have)
    return m


def strip_qdq(model, patterns):
    """Remove the Q/DQ pairs on the inputs of the matching nodes, weights included, like ModelOpt's nodes_to_exclude.
    A pair that another node also reads stays for that node."""
    m = onnx.ModelProto()
    m.CopyFrom(model)
    prod = {o: n for n in m.graph.node for o in n.output}
    hit = []
    for n in m.graph.node:
        if any(re.match(p, n.name) for p in patterns):
            hit.append(n.name)
            for i, t in enumerate(n.input):
                d = prod.get(t)
                if d is not None and d.op_type == "DequantizeLinear":
                    n.input[i] = prod[d.input[0]].input[0]
    if not hit:
        raise SystemExit(f"no node matches {patterns}")
    return m


def fp32_scales(model):
    """Q/DQ in FP32 with Casts around them, the rest stays FP16. The scale values are the FP16 ones, only the type changes."""
    from onnx import helper, numpy_helper

    m = onnx.ModelProto()
    m.CopyFrom(model)
    init = {t.name: t for t in m.graph.initializer}
    nodes, done = [], set()
    for n in m.graph.node:
        if n.op_type not in ("QuantizeLinear", "DequantizeLinear"):
            nodes.append(n)
            continue
        name = n.input[1] + "_fp32"
        if name not in done:
            done.add(name)
            m.graph.initializer.append(numpy_helper.from_array(numpy_helper.to_array(init[n.input[1]]).astype(np.float32), name))
        n.input[1] = name
        if n.op_type == "QuantizeLinear":
            nodes.append(helper.make_node("Cast", [n.input[0]], [n.name + "_in32"], n.name + "_cast", to=FLOAT))
            n.input[0] = n.name + "_in32"
            nodes.append(n)
        else:
            out = n.output[0]
            n.output[0] = n.name + "_out32"
            nodes += [n, helper.make_node("Cast", [n.output[0]], [out], n.name + "_cast", to=HALF)]
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    del m.graph.value_info[:]
    return onnx.shape_inference.infer_shapes(m)


def ort_runner(model):
    import onnxruntime as ort
    from polygraphy.backend.onnxrt import OnnxrtRunner

    ort.preload_dlls()
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    return OnnxrtRunner(ort.InferenceSession(model.SerializeToString(), so,
                                             providers=["CUDAExecutionProvider", "CPUExecutionProvider"]), name="ort")


def trt_engine(model):
    import tensorrt as trt
    from polygraphy.backend.trt import engine_from_network, network_from_onnx_bytes

    def config(builder, network):
        c = builder.create_builder_config()
        c.set_flag(trt.BuilderFlag.TF32)
        c.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        return c

    builder, network, _ = network_from_onnx_bytes(model.SerializeToString())
    return engine_from_network((builder, network), config(builder, network))


def images(n):
    from pipeline import preprocess

    out = []
    for name in pick("val2017", n, 0):
        with Image.open(COCO_DIR / "val2017" / name) as img:
            out.append({"images": preprocess(img)[None].contiguous().numpy()})
    return out


def engine_layers(engine):
    import tensorrt as trt

    info = json.loads(engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    return [x for x in info["Layers"] if layer_precision(x) not in ("sync", "noop")]


def short(layer):
    side = lambda ts: [f"{t.get('Datatype')}{t.get('Dimensions')}" for t in ts]
    return {"name": layer["Name"][:200], "type": layer["LayerType"], "kernel": (layer.get("TacticName") or "")[:90],
            "reads": side(layer["Inputs"]), "writes": side(layer["Outputs"]),
            "onnx": re.findall(r"\[ONNX Layer: ([^\]]+)\]", layer.get("Metadata") or "")}


def error(got, ref):
    """One tensor over all images."""
    d2 = r2 = top = peak = 0.0
    nan = 0
    for g, r in zip(got, ref):
        g, r = g.astype(np.float64), r.astype(np.float64)
        nan += int((~np.isfinite(g)).sum())
        ok = np.isfinite(g) & np.isfinite(r)
        d = np.abs(g - r)[ok]
        d2, r2 = d2 + float((d**2).sum()), r2 + float((r[ok] ** 2).sum())
        top, peak = max(top, float(d.max(initial=0))), max(peak, float(np.abs(r[ok]).max(initial=0)))
    return {"rel_l2": (d2 / r2) ** 0.5 if r2 else None, "max_abs_diff": top, "ort_abs_max": peak, "trt_non_finite": nan}


def run_segment(model, path, seg, feeds, n_images):
    """feeds: ONNX Runtime's values of every cut tensor, one dict per image."""
    from polygraphy.backend.trt import TrtRunner
    from polygraphy.comparator import Comparator

    names_in, names_out = seg["inputs"], list(dict.fromkeys([*seg["outputs"], *seg.get("expose", [])]))
    part = Extractor(model).extract_model(names_in, seg["outputs"])
    part = add_outputs(onnx.shape_inference.infer_shapes(part), seg.get("expose", []))
    used = {t for n in part.graph.node for t in n.input}
    for i in [i for i in part.graph.input if i.name not in used]:
        part.graph.input.remove(i)
    data = [{i.name: f[i.name] for i in part.graph.input} for f in feeds]
    for i in part.graph.input:  # fixed shapes, the cut tensors have unknown dimensions in the model
        del i.type.tensor_type.shape.dim[:]
        i.type.tensor_type.shape.dim.extend(onnx.TensorShapeProto.Dimension(dim_value=d) for d in data[0][i.name].shape)
    del part.graph.value_info[:]
    engine = trt_engine(part)
    layers = engine_layers(engine)
    res = Comparator.run([ort_runner(part), TrtRunner(engine, name="trt")], data_loader=data, warm_up=0)
    ort_out, trt_out = (res[k] for k in res.keys())
    errors = {n: error([x[n] for x in trt_out], [x[n] for x in ort_out]) for n in names_out}
    row = {"date": now().isoformat(timespec="seconds"), "onnx": str(path), "segment": seg["name"], "images": n_images,
           "inputs": [i.name for i in part.graph.input], "outputs": seg["outputs"], "exposed": seg.get("expose", []),
           "qdq_removed_from": seg.get("strip", []), "fp32_scales": bool(seg.get("fp32_scales")),
           "nodes": len(part.graph.node), "errors": errors,
           "int8_products": [short(x) for x in layers if x["LayerType"] in ("gemm", "fusion") or "mha" in x["Name"]]}
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"\n{seg['name']}: {len(part.graph.node)} nodes, {len(layers)} layers")
    for n, e in errors.items():
        rel = "   -  " if e["rel_l2"] is None else f"{e['rel_l2']:.4f}"
        print(f"  rel_l2 {rel}  max diff {e['max_abs_diff']:9.3f} of {e['ort_abs_max']:9.3f}  nan {e['trt_non_finite']:5d}  {n}")
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["graph", "segment", "segments"])
    p.add_argument("onnx")
    p.add_argument("--match", default="")
    p.add_argument("--name", default="segment")
    p.add_argument("--inputs", nargs="+", default=[])
    p.add_argument("--outputs", nargs="+", default=[])
    p.add_argument("--expose", nargs="*", default=[])
    p.add_argument("--list", help="JSON file with the segments")
    p.add_argument("--images", type=int, default=4)
    args = p.parse_args()
    model = load(args.onnx)

    if args.step == "graph":
        shape = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in model.graph.value_info}
        init = {t.name for t in model.graph.initializer}
        for n in model.graph.node:
            if re.search(args.match, n.name) and n.op_type != "Constant":
                print(n.op_type, n.name, "<-", [i for i in n.input if i not in init], "->", [(o, shape.get(o)) for o in n.output])
        return

    segs = json.load(open(args.list)) if args.step == "segments" else [
        {"name": args.name, "inputs": args.inputs, "outputs": args.outputs, "expose": args.expose}]
    cuts = list(dict.fromkeys(t for s in segs for t in s["inputs"] if t != "images"))
    pics = images(args.images)
    if cuts:
        ref = ort_runner(add_outputs(model, cuts))
        with ref:
            feeds = [{**x, **{k: v.copy() for k, v in ref.infer(x).items() if k in cuts}} for x in pics]
    else:
        feeds = pics
    for s in segs:
        m = strip_qdq(model, s["strip"]) if s.get("strip") else model
        try:
            run_segment(fp32_scales(m) if s.get("fp32_scales") else m, args.onnx, s, feeds, args.images)
        except Exception as e:  # one segment that cannot be cut must not stop the others
            print(f"\n{s['name']}: FAILED {type(e).__name__}: {str(e)[:300]}")


if __name__ == "__main__":
    main()
