"""FP8 (E4M3) PTQ of the FP32 ONNX model with ModelOpt, and a record of what it did.

Same calibration images and pre-processing as D2 (first --images of the seed 0 train2017 list), same input file check.
Only the quantize mode, the calibration method, the images and the output path are passed to ModelOpt, so everything
else is ModelOpt's own FP8 default (op types Gemm, MatMul, Conv and residual Add, GEMV MatMul and unsupported Conv
excluded, MHA MatMuls quantized when they fit the fused-MHA pattern, FP16 as high precision type).

ModelOpt 0.49.0, modelopt/onnx/quantization/fp8.py: the FP8 flow runs an INT8 calibration (ONNX Runtime) and then
rescales every scale by 448/127 (int8_to_fp8). Its docstring says "This conversion works only for max calibrated INT8
models", so the method is `max`, although the Python and CLI default of ModelOpt 0.49.0 for quantize_mode=fp8 is
`entropy`.

ModelOpt overwrites its input file, so it gets a temporary copy (CLAUDE.md).

--size 1920 uses the plain 1920x1088 resize of d2b_run.py (as D4 did); --onnx and --image-list select the model and the
calibration list of F1920c.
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

import onnx

import d2_quantize
from common import RESULTS_DIR, ROOT, check_calib_method, now, pkg_version, repo_commit

OUT_DIR = ROOT / "engines" / "FP8_onnx"


def graph_facts(model):
    """Which nodes read a DequantizeLinear output (directly or through Cast), and the Q/DQ types."""
    g = model.graph
    producer = {o: n for n in g.node for o in n.output}
    init = {t.name: t for t in g.initializer}
    types = Counter()
    for n in g.node:
        if n.op_type == "QuantizeLinear":
            zp = next((i for i in n.input[2:3]), None)
            if zp in init:
                types[onnx.TensorProto.DataType.Name(init[zp].data_type)] += 1
            else:
                types["no zero point initializer"] += 1
    fed = {}
    for n in g.node:
        if n.op_type in ("QuantizeLinear", "DequantizeLinear"):
            continue
        for t in n.input:
            p = producer.get(t)
            while p is not None and p.op_type == "Cast":
                p = producer.get(p.input[0])
            if p is not None and p.op_type == "DequantizeLinear":
                fed.setdefault(n.name, set()).add(t)
    return {"q_nodes": sum(n.op_type == "QuantizeLinear" for n in g.node),
            "dq_nodes": sum(n.op_type == "DequantizeLinear" for n in g.node),
            "q_zero_point_types": dict(types),
            "nodes_reading_dq": sorted(fed),
            "nodes_reading_dq_by_op": dict(Counter(n.op_type for n in g.node if n.name in fed)),
            "initializer_types": dict(Counter(onnx.TensorProto.DataType.Name(t.data_type) for t in g.initializer).most_common())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", default="engines/dfine-m_fp32.onnx")
    p.add_argument("--method", default="max")
    p.add_argument("--images", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--experiment", default="FP8")
    p.add_argument("--tag", required=True)
    p.add_argument("--size", type=int, choices=[640, 1920], default=640)
    p.add_argument("--source-record", help="1920: JSON with the sha256 of --onnx, key sha256 (D2b_export.json style)")
    p.add_argument("--image-list", help="calibration list JSON with a files key; default the seed 0 list of D2")
    args = p.parse_args()
    method = check_calib_method(args.method)

    if args.source_record:  # a model that is not the D1 export
        expected = json.loads((ROOT / args.source_record).read_text())["sha256"]
        sha = hashlib.sha256((ROOT / args.onnx).read_bytes()).hexdigest()
        if sha != expected:
            raise SystemExit(f"{args.onnx} sha256 {sha} is not {expected} of {args.source_record}")
        d2_quantize.check_source = lambda path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        source_sha = sha
    else:
        source_sha = d2_quantize.check_source(args.onnx)
    if args.size == 1920:
        from d2b_run import preprocess

        d2_quantize.preprocess = preprocess

    import modelopt

    fp8 = import_module("modelopt.onnx.quantization.fp8")
    mq = import_module("modelopt.onnx.quantization.quantize")
    ortq = import_module("modelopt.onnx.quantization.ort_quantization")

    if args.image_list:
        names = json.loads((ROOT / args.image_list).read_text())["files"][:args.images]
        list_path = ROOT / args.image_list
        if len(names) != args.images:
            raise SystemExit(f"{args.image_list} has {len(names)} images, not {args.images}")
    else:
        names, list_path = d2_quantize.save_list(args.images, args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"dfine-m_fp8_{args.tag}.onnx"

    excluded, times = {}, {}
    d2_quantize.recorder(mq, "find_nodes_from_mha_to_exclude", "mha", excluded)
    d2_quantize.recorder(fp8, "find_nodes_from_matmul_to_exclude", "matmul_gemv_or_small", excluded)
    d2_quantize.recorder(fp8, "find_nodes_from_convs_to_exclude", "conv_unsupported", excluded)
    find, op_types = fp8._find_nodes_to_quantize, {}

    def find_recorded(graph, quantizable_op_types, nodes_to_exclude=None):
        op_types["default_set"] = sorted(quantizable_op_types)
        op_types["node_op"] = {n.name: n.op for n in graph.nodes}
        nodes, partial = find(graph, quantizable_op_types, nodes_to_exclude)
        op_types["partial_inputs_without_qdq"] = len(partial)
        return nodes, partial

    fp8._find_nodes_to_quantize = find_recorded
    start_qdq = ortq.QDQQuantizer.quantize_model

    def quantize_model(self):
        times["ranges_done"] = time.perf_counter()
        return start_qdq(self)

    ortq.QDQQuantizer.quantize_model = quantize_model
    static, chosen = fp8.quantize_static, {}

    def quantize_static(*a, **kw):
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
        return static(*a, **kw)

    fp8.quantize_static = quantize_static

    reader = d2_quantize.ImageReader(names)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="fp8_quantize_") as tmp:
        source = shutil.copyfile(ROOT / args.onnx, Path(tmp) / Path(args.onnx).name)
        mq.quantize(str(source), quantize_mode="fp8", calibration_method=method, calibration_data_reader=reader,
                    output_path=str(out))
    total = time.perf_counter() - t0
    if hashlib.sha256((ROOT / args.onnx).read_bytes()).hexdigest() != source_sha:
        raise SystemExit("the source ONNX file changed")
    if reader.i != args.images:
        raise SystemExit(f"ModelOpt used {reader.i} of {args.images} images")

    model = onnx.load(str(out))
    onnx.checker.check_model(str(out))
    node_op = op_types.pop("node_op")
    facts = graph_facts(model)
    result = {
        "date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(),
        "modelopt": modelopt.__version__, "onnxruntime": pkg_version("onnxruntime-gpu"),
        "quantize_mode": "fp8", "input_onnx": args.onnx, "input_onnx_sha256": source_sha,
        "output": str(out.relative_to(ROOT)), "output_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "calib_method": method, "calib_images": args.images, "seed": args.seed,
        "image_list": str(list_path.relative_to(ROOT)), "size": args.size,
        "settings": "ModelOpt FP8 defaults, only quantize_mode=fp8, calibration_method, calibration_data_reader and output_path passed",
        "opset": {o.domain or "ai.onnx": o.version for o in model.opset_import},
        "calibration_s": times["ranges_done"] - reader.first_call, "total_s": total,
        "peak_ram_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "calibration_providers": chosen["providers_used"], "ort_options": chosen["options"],
        "nodes_selected": len(chosen["nodes"]),
        "nodes_selected_by_op_type": dict(Counter(node_op[n] for n in chosen["nodes"]).most_common()),
        "nodes_selected_names": chosen["nodes"],
        "op_types": op_types, "excluded_nodes": excluded,
        **facts,
    }
    path = RESULTS_DIR / f"{args.experiment}_quantize_{args.tag}.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    short = ("nodes_selected_names", "nodes_reading_dq", "excluded_nodes")
    print(json.dumps({k: v for k, v in result.items() if k not in short}, indent=1))
    print(path)


if __name__ == "__main__":
    main()
