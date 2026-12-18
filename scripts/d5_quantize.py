# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5: INT8 Q/DQ ONNX models of YOLO26m with ModelOpt, in the main environment.

  scripts/gpu_run.sh python scripts/d5_quantize.py --variant entropy --size 640

Variants, both on the same 500 train2017 images of the seed 0 list, pre-processed with YOLO26's own steps (d5_calib.py):
  entropy      D2's settings: only calibration_method=entropy, the calibration data and output_path are passed, the
               rest are ModelOpt's defaults. ONNX Runtime's default providers calibrate on the GPU (D2 recorded
               CUDAExecutionProvider), so this runs under the GPU lock.
  ultralytics  the recipe of Ultralytics 8.4.242 (utils/export/engine.py): nodes_to_exclude = its head_output_pattern,
               calibration_eps=["cpu"], high_precision_dtype="fp16", calibration method ModelOpt's default (entropy,
               passed explicitly here). Differences from the recipe: 500 images instead of its 512, and a data reader
               instead of one array, because 500 images at 1088x1920 take 12.5 GB as float32.
               CPU only, but long and heavy: also run it under the GPU lock, so no measurement is disturbed.
ModelOpt always gets a temporary copy: it can overwrite the file it is given.
Output: engines/D5/yolo26m_<HxW>_int8-<variant>-n500.onnx, results/D5_quantize_<variant>_<HxW>.json
"""

import argparse
import hashlib
import json
import re
import resource
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path

import onnx

import modelopt
from common import RESULTS_DIR, ROOT, check_calib_method, now, pkg_version, repo_commit
from d5_yolo import CALIB_IMAGES, SEED, SIZES, CalibReader, calib_files, head_output_pattern, onnx_path, tag
from modelopt.onnx.quantization import quantize

QUANTIZABLE = {"Conv", "ConvTranspose", "MatMul", "Gemm"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def options(variant, names):
    if variant == "entropy":
        return {"calibration_method": check_calib_method("entropy")}
    return {"calibration_method": check_calib_method("entropy"), "calibration_eps": ["cpu"],
            "nodes_to_exclude": [head_output_pattern(names).pattern], "high_precision_dtype": "fp16"}


def summary(model):
    """Q/DQ counts and the quantizable-type nodes whose inputs have no DequantizeLinear, i.e. left in float."""
    g = model.graph
    producer = {o: n for n in g.node for o in n.output}
    # quantized if the activation input, the first one, comes out of a DequantizeLinear
    fed = lambda n: bool(n.input) and getattr(producer.get(n.input[0]), "op_type", None) == "DequantizeLinear"
    float_nodes = [n.name for n in g.node if n.op_type in QUANTIZABLE and not fed(n)]
    return {"nodes": len(g.node), "QuantizeLinear": sum(n.op_type == "QuantizeLinear" for n in g.node),
            "DequantizeLinear": sum(n.op_type == "DequantizeLinear" for n in g.node),
            "quantizable_type_nodes": sum(n.op_type in QUANTIZABLE for n in g.node),
            "quantizable_type_nodes_without_qdq": len(float_nodes), "nodes_without_qdq": float_nodes,
            "op_types": dict(Counter(n.op_type for n in g.node).most_common())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["entropy", "ultralytics"], required=True)
    p.add_argument("--size", choices=list(SIZES), required=True)
    p.add_argument("--images", type=int, default=CALIB_IMAGES,
                   help=f"calibration images, the first n of the list. Fewer than {CALIB_IMAGES} only for a timing trial")
    args = p.parse_args()
    source = onnx_path(args.size, "fp32")
    names = [n.name for n in onnx.load(str(source), load_external_data=False).graph.node]
    opts = options(args.variant, names)
    out = onnx_path(args.size, f"int8-{args.variant}-n{args.images}")
    files = calib_files(args.size, args.images)
    before = sha(source)
    with tempfile.TemporaryDirectory(prefix="d5_quantize_") as tmp:
        copy = shutil.copyfile(source, Path(tmp) / source.name)
        t0 = time.perf_counter()
        # ModelOpt writes its intermediate files next to output_path, so the output is written in tmp too
        tmp_out = Path(tmp) / "out" / out.name
        tmp_out.parent.mkdir()
        quantize(str(copy), quantize_mode="int8", calibration_data_reader=CalibReader(files), output_path=str(tmp_out), **opts)
        seconds = time.perf_counter() - t0
        shutil.copyfile(tmp_out, out)
    if sha(source) != before:
        raise SystemExit("the shared FP32 model changed")
    model = onnx.load(str(out))
    record = {
        "date": now().isoformat(timespec="seconds"), "timing_trial": args.images != CALIB_IMAGES, "repo_commit": repo_commit(), "modelopt": modelopt.__version__,
        "onnxruntime": pkg_version("onnxruntime-gpu"), "variant": args.variant, "size": tag(args.size),
        "input": str(source.relative_to(ROOT)), "input_sha256": before, "output": str(out.relative_to(ROOT)), "output_sha256": sha(out),
        "options": {k: v for k, v in opts.items()}, "quantize_mode": "int8",
        "calibration": {"split": "train2017", "seed": SEED, "images": len(files), "dir": str(files[0].parent.relative_to(ROOT)),
                        "preprocessing": "d5_yolo.letterbox, YOLO26 val steps", "reader": "d5_yolo.CalibReader, one image per batch"},
        "excluded_by_pattern": [n for n in names if any(re.match(pat, n) for pat in opts.get("nodes_to_exclude", []))],
        "seconds": seconds,
        # peak resident memory of this process (KiB on Linux): ONNX Runtime keeps the calibrated tensors of every image in RAM
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, **summary(model),
    }
    path = RESULTS_DIR / f"D5_quantize_{args.variant}_{tag(args.size)}_n{args.images}.json"
    path.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k not in ("nodes_without_qdq", "op_types", "excluded_by_pattern")}, indent=1))


if __name__ == "__main__":
    main()
