"""INT8 PTQ of the FP32 ONNX model with ModelOpt, all defaults, and a record of what it did.

Calibration images are the first --images of the fixed-seed train2017 list (scripts/selection.py), pre-processed by
the same function as the evaluation. They are loaded one at a time, so the images themselves need almost no RAM.

Only the calibration method, the images and the output path are passed to modelopt.onnx.quantization.quantize. The
wrappers below record which nodes ModelOpt excludes and how long its calibration step takes. They change nothing.

ModelOpt 0.49.0 overwrites its input file: _load_onnx_model calls onnx.shape_inference.infer_shapes_path(onnx_path)
without an output path. It therefore gets a temporary copy, and the source file's hash is checked against the D1
export record before and after the run.

calibration_s  from the first calibration image to the finished activation ranges, image loading included
total_s        the whole quantize() call
peak_ram_mib   highest resident memory of this process (ru_maxrss), so run one configuration per process
"""

import argparse
import hashlib
import json
import resource
import shutil
import tempfile
import time
from collections import Counter
from importlib import import_module
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from onnxruntime.quantization.calibrate import CalibrationDataReader
from PIL import Image

from common import COCO_DIR, RESULTS_DIR, ROOT, check_calib_method, now, pkg_version, repo_commit
from pipeline import preprocess
from selection import pick

OUT_DIR = ROOT / "engines" / "D2_onnx"
LIST_DIR = RESULTS_DIR / "D2_image_lists"


class ImageReader(CalibrationDataReader):
    """Lazy reader with the interface of ModelOpt's CalibrationDataProvider."""

    def __init__(self, names):
        self.names, self.i = names, 0
        self.first_call = None

    def load(self, i):
        with Image.open(COCO_DIR / "train2017" / self.names[i]) as img:
            return {"images": preprocess(img)[None].numpy()}

    def get_first(self):
        return self.load(0)

    def get_next(self):
        if self.first_call is None:
            self.first_call = time.perf_counter()
        if self.i >= len(self.names):
            return None
        self.i += 1
        if self.i % 25 == 0 or self.i == len(self.names):
            print(f"calibration image {self.i}/{len(self.names)}, {time.perf_counter() - self.first_call:.0f} s", flush=True)
        return self.load(self.i - 1)

    def rewind(self):
        self.i = 0


def save_list(n, seed):
    names = pick("train2017", n, seed)
    LIST_DIR.mkdir(parents=True, exist_ok=True)
    path = LIST_DIR / f"train2017_seed{seed}_n{n}.json"
    if path.exists():
        if json.loads(path.read_text())["files"] != names:
            raise SystemExit(f"{path} does not match the selection")
    else:
        path.write_text(json.dumps({
            "split": "train2017", "seed": seed, "n": n, "date": now().isoformat(timespec="seconds"),
            "method": "sorted file names, random.Random(seed).shuffle, first n", "files": names,
        }, indent=1) + "\n")
    return names, path


def recorder(module, name, key, store):
    """Replace module.name with a wrapper that stores a copy of the returned list."""
    original = getattr(module, name)

    def wrapped(*args, **kwargs):
        before = set(args[2] or []) if key == "mha" else set()
        out = original(*args, **kwargs)
        store[key] = sorted(set(out or []) - before)
        return out

    setattr(module, name, wrapped)


def qdq_facts(model):
    """What the Q/DQ nodes of the final model look like."""
    g = model.graph
    init = {t.name: t for t in g.initializer}
    producer = {o: n for n in g.node for o in n.output}
    consumers = {}
    for n in g.node:
        for t in n.input:
            consumers.setdefault(t, []).append(n)

    def source_is_constant(name):
        while name in producer and producer[name].op_type in ("Cast", "Identity"):
            name = producer[name].input[0]
        return name in init or (name in producer and producer[name].op_type == "Constant")

    def const(name):
        if name in init:
            return numpy_helper.to_array(init[name])
        return numpy_helper.to_array(producer[name].attribute[0].t)

    q = [n for n in g.node if n.op_type == "QuantizeLinear"]
    dq = [n for n in g.node if n.op_type == "DequantizeLinear"]
    kinds, pairs = Counter(), {"activation": 0, "weight": 0}
    scales, act_scales, nonzero_zp = [], {}, 0
    for n in q:
        kind = "weight" if source_is_constant(n.input[0]) else "activation"
        scale = const(n.input[1])
        zp = const(n.input[2]) if len(n.input) > 2 and n.input[2] else np.zeros(1, np.int8)
        nonzero_zp += int((zp != 0).any())
        kinds[f"{kind}, {'per-channel' if scale.size > 1 else 'per-tensor'}, {zp.dtype}, scale {scale.dtype}"] += 1
        scales.append(scale.astype(np.float64).ravel())
        if kind == "activation":
            act_scales[n.input[0]] = float(scale.ravel()[0])
        pairs[kind] += any(c.op_type == "DequantizeLinear" for c in consumers.get(n.output[0], []))
    fed = {}
    for d in dq:
        stack = list(consumers.get(d.output[0], []))
        while stack:
            c = stack.pop()
            if c.op_type == "Cast":
                stack += consumers.get(c.output[0], [])
            else:
                fed[c.name] = c.op_type
    all_scales = np.concatenate(scales)
    weight_ops = Counter()
    for n in q:
        if source_is_constant(n.input[0]):
            users = {c.op_type for d in consumers.get(n.output[0], []) for c in consumers.get(d.output[0], [])}
            axis = next((a.i for a in n.attribute if a.name == "axis"), None)
            per = f"per-channel axis {axis}" if const(n.input[1]).size > 1 else "per-tensor"
            weight_ops[f"{'+'.join(sorted(users))}: {per}"] += 1
    return {
        "q_nodes": len(q), "dq_nodes": len(dq), "qdq_pairs": pairs, "quantize_nodes_by_kind": dict(kinds),
        "nonzero_zero_points": nonzero_zp,
        "scale_min": float(all_scales.min()), "scale_max": float(all_scales.max()),
        "zero_scales": int((all_scales == 0).sum()),
        "scales_at_fp16_minimum": int((all_scales <= 6e-8).sum()), "scales_total": int(all_scales.size),
        "weights_by_op": dict(weight_ops),
        "dq_consumers_by_op_type": dict(Counter(fed.values()).most_common()),
        "dq_consumers": fed, "activation_scales": act_scales,
    }


def check_source(path):
    """Stop if the FP32 model is not the file D1 exported."""
    sha = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    expected = json.loads((RESULTS_DIR / "onnx_export_D1.json").read_text())["sha256"]
    if sha != expected:
        raise SystemExit(f"{path} has sha256 {sha}, the D1 export record says {expected}")
    return sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", default="engines/dfine-m_fp32.onnx")
    p.add_argument("--method", required=True)
    p.add_argument("--images", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--experiment", default="D2")
    p.add_argument("--tag", help="file name part of a diagnosis variant, default <method>-n<images>")
    p.add_argument("--exclude", nargs="+", default=[], help="node name patterns for ModelOpt's nodes_to_exclude")
    p.add_argument("--fp32-ops", nargs="+", default=[], help="op types for ModelOpt's op_types_to_exclude_fp16")
    p.add_argument("--high-precision", choices=["fp16", "fp32"], default="fp16", help="type of the layers that are not INT8")
    p.add_argument("--trial-dir", help="write everything there instead, for a test run")
    args = p.parse_args()
    method = check_calib_method(args.method)
    source_sha = check_source(args.onnx)
    options = {}
    if args.exclude:
        options["nodes_to_exclude"] = list(args.exclude)
    if args.fp32_ops:
        options["op_types_to_exclude_fp16"] = list(args.fp32_ops)
    if args.high_precision != "fp16":
        options["high_precision_dtype"] = args.high_precision
    if options and (args.experiment == "D2" or not args.tag):
        raise SystemExit("a run with other than default options needs its own --experiment and --tag")
    settings = "ModelOpt defaults, only calibration_method, calibration_data_reader and output_path passed"
    if options:
        settings += f", and {json.dumps(options)}"

    import modelopt
    # import_module, because the package exports a function that is also called quantize
    int8, ortq, mq = (import_module(f"modelopt.onnx.quantization.{m}") for m in ("int8", "ort_quantization", "quantize"))

    if args.trial_dir:
        names, list_path = pick("train2017", args.images, args.seed), None
        out_dir = res_dir = Path(args.trial_dir)
    else:
        names, list_path = save_list(args.images, args.seed)
        out_dir, res_dir = OUT_DIR, RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{method}-n{args.images}"
    out = out_dir / f"dfine-m_int8_{tag}.onnx"

    excluded, times = {}, {}
    recorder(mq, "find_nodes_from_mha_to_exclude", "mha", excluded)
    recorder(int8, "find_nodes_from_matmul_to_exclude", "matmul_gemv_or_small", excluded)
    recorder(int8, "find_nodes_from_convs_to_exclude", "conv_unsupported", excluded)
    find, op_types = int8._find_nodes_to_quantize, {}

    def find_recorded(graph, quantizable_op_types, nodes_to_exclude=None):
        op_types["default_set"] = sorted(quantizable_op_types)
        op_types["model"] = dict(Counter(n.op for n in graph.nodes).most_common())
        op_types["node_op"] = {n.name: n.op for n in graph.nodes}
        nodes, partial = find(graph, quantizable_op_types, nodes_to_exclude)
        op_types["partial_inputs_without_qdq"] = len(partial)
        return nodes, partial

    int8._find_nodes_to_quantize = find_recorded
    start_qdq = ortq.QDQQuantizer.quantize_model

    def quantize_model(self):
        times["ranges_done"] = time.perf_counter()
        return start_qdq(self)

    ortq.QDQQuantizer.quantize_model = quantize_model
    static, chosen = int8.quantize_static, {}

    def quantize_static(*a, **kw):
        # ModelOpt patches create_calibrator just before this call, so it can only be wrapped here
        create = ortq.calibrate.create_calibrator

        def create_recorded(*ca, **ckw):
            calibrator = create(*ca, **ckw)
            chosen["providers_used"] = calibrator.infer_session.get_providers()
            return calibrator

        ortq.calibrate.create_calibrator = create_recorded
        chosen["nodes"] = list(kw["nodes_to_quantize"])
        chosen["options"] = {k: kw["extra_options"].get(k) for k in (
            "ActivationSymmetric", "QuantizeBias", "AddQDQPairToWeight", "DedicatedQDQPair",
            "QDQOpTypePerChannelSupportToAxis")} | {"per_channel": kw["per_channel"]}
        chosen["shared_scale_groups"] = len({frozenset(v) for v in kw["extra_options"].get("group_qdq_tensors", {}).values()})
        return static(*a, **kw)

    int8.quantize_static = quantize_static

    reader = ImageReader(names)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="d2_quantize_") as tmp:
        source = shutil.copyfile(ROOT / args.onnx, Path(tmp) / Path(args.onnx).name)
        mq.quantize(str(source), calibration_method=method, calibration_data_reader=reader, output_path=str(out), **options)
    total = time.perf_counter() - t0
    check_source(args.onnx)
    if reader.i != args.images:
        raise SystemExit(f"ModelOpt used {reader.i} of {args.images} images")

    model = onnx.load(str(out))
    onnx.checker.check_model(str(out))
    node_op = op_types.pop("node_op")
    facts = qdq_facts(model)
    candidates = [n for n, op in node_op.items() if op in op_types["default_set"]]
    left_out = [n for n in candidates if n not in chosen["nodes"]]
    result = {
        "date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(),
        "modelopt": modelopt.__version__, "onnxruntime": pkg_version("onnxruntime-gpu"),
        "input_onnx": args.onnx, "input_onnx_sha256": source_sha,
        "output": str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out),
        "output_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "calib_method": method, "calib_images": args.images, "seed": args.seed,
        "image_list": str(list_path.relative_to(ROOT)) if list_path else None,
        "settings": settings,
        "opset": {o.domain or "ai.onnx": o.version for o in model.opset_import},
        "io_types": {t.name: onnx.TensorProto.DataType.Name(t.type.tensor_type.elem_type)
                     for t in [*model.graph.input, *model.graph.output]},
        "calibration_s": times["ranges_done"] - reader.first_call, "total_s": total,
        "peak_ram_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "calibration_providers": chosen["providers_used"], "ort_options": chosen["options"],
        "shared_scale_groups": chosen["shared_scale_groups"],
        "nodes_selected": len(chosen["nodes"]),
        "nodes_selected_by_op_type": dict(Counter(node_op[n] for n in chosen["nodes"]).most_common()),
        "nodes_selected_names": chosen["nodes"],
        "op_types": op_types, "excluded_nodes": excluded,
        "quantizable_type_nodes": len(candidates),
        "quantizable_type_nodes_not_selected": dict(Counter(node_op[n] for n in left_out).most_common()),
        "quantizable_type_node_names_not_selected": left_out,
        "initializer_types": dict(Counter(
            onnx.TensorProto.DataType.Name(t.data_type) for t in model.graph.initializer).most_common()),
        "casts": sum(n.op_type == "Cast" for n in model.graph.node),
        **facts,
    }
    path = res_dir / f"{args.experiment}_quantize_{tag}.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    short = ("nodes_selected_names", "dq_consumers", "activation_scales", "quantizable_type_node_names_not_selected", "excluded_nodes")
    print(json.dumps({k: v for k, v in result.items() if k not in short}, indent=1))
    print(path)


if __name__ == "__main__":
    main()
