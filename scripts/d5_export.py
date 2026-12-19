# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5: ONNX export of YOLO26m with the NMS-free (one-to-one) head, CPU only, in .condaenv-yolo.

  source scripts/d5a_env.sh && CUDA_VISIBLE_DEVICES= scripts/d5a_yield.sh python scripts/d5_export.py

For each size (640x640 and 1088x1920): Ultralytics' own export, format onnx, nms=False (one-to-one head), max_det=300
(the value of its val), opset 19, fixed input 1x3xHxW, simplify=False, half=False, on the CPU. This is the TorchScript
exporter (torch.onnx.export, dynamo=False) as for D-FINE in D1, without onnxslim, as D-FINE's ONNX.
The export runs on a copy of the weights in a temporary folder, so nothing is written next to the shared weights.

Checks: onnx.checker (full), inputs and outputs, node names of the two sizes, and ONNX Runtime (CPU) against PyTorch
(CPU, the same AutoBackend set-up as yolo_pipeline.TorchBackend) on --images val2017 images of the seed 0 list,
pre-processed by d5_yolo.letterbox at that size.
Output: engines/D5/yolo26m_<HxW>_fp32.onnx, results/D5_export.json
"""

# Ultralytics writes settings to the home folder, sends usage events and installs packages unless the variables of
# scripts/d5a_env.sh are set. Without them, stop before anything else is imported.
import os  # noqa: E402
import sys  # noqa: E402

_wrong = [k for k, v in (("YOLO_OFFLINE", "true"), ("YOLO_AUTOINSTALL", "false"), ("PYTHONNOUSERSITE", "1")) if os.environ.get(k) != v]
_wrong += [k for k in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR") if f"{os.sep}data{os.sep}d5a_yolo{os.sep}" not in os.environ.get(k, "") + os.sep]
if _wrong:
    sys.exit(f"not set as scripts/d5a_env.sh sets them: {', '.join(_wrong)}. Run `source scripts/d5a_env.sh` first.")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common import COCO_DIR, RESULTS_DIR, ROOT, now, pkg_version  # noqa: E402
from d5_yolo import ONNX_DIR, OUTPUT, SIZES, onnx_path, preprocess_for, tag  # noqa: E402
from pipeline import OrtBackend  # noqa: E402
from selection import pick  # noqa: E402
from yolo_pipeline import MAX_DET, WEIGHTS, TorchBackend, load  # noqa: E402

OPSET = 19
SETTINGS = {"format": "onnx", "nms": False, "max_det": MAX_DET, "opset": OPSET, "dynamic": False, "simplify": False,
            "half": False, "batch": 1, "device": "cpu"}


def export(size):
    from ultralytics import YOLO

    with tempfile.TemporaryDirectory(prefix="d5_export_") as tmp:
        weights = shutil.copyfile(ROOT / WEIGHTS, Path(tmp) / Path(WEIGHTS).name)
        made = YOLO(str(weights)).export(imgsz=list(SIZES[size]), **SETTINGS)
        out = onnx_path(size, "fp32")
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(made, out)
    return out


def describe(path):
    import onnx

    m = onnx.load(str(path))
    onnx.checker.check_model(m, full_check=True)
    shape = lambda v: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
    dtype = lambda v: onnx.TensorProto.DataType.Name(v.type.tensor_type.elem_type)
    return m, {
        "file": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "ir_version": m.ir_version, "opset": {o.domain or "ai.onnx": o.version for o in m.opset_import},
        "inputs": {v.name: {"shape": shape(v), "dtype": dtype(v)} for v in m.graph.input},
        "outputs": {v.name: {"shape": shape(v), "dtype": dtype(v)} for v in m.graph.output},
        "nodes": len(m.graph.node), "op_types": dict(Counter(n.op_type for n in m.graph.node).most_common()),
        "metadata": {p.key: p.value for p in m.metadata_props if p.key in ("imgsz", "end2end", "max_det", "version", "task", "batch")},
    }


def compare(path, size, n):
    """ONNX Runtime (CPU) against PyTorch (CPU) on n val images."""
    torch_side, ort_side = TorchBackend(ROOT / WEIGHTS, device="cpu"), OrtBackend(path, outputs=(OUTPUT,))
    prep = preprocess_for(size)
    rows = []
    for name in pick("val2017", n, 0):
        x, _ = prep(load(COCO_DIR / "val2017" / name))
        a = torch_side(x[None])[0][0].double().numpy()
        b = ort_side(x[None])[0][0].double().numpy()
        conf = a[:, 4] >= 0.3
        matched = []
        for det in a[conf]:  # nearest ONNX Runtime detection of the same class
            same = b[b[:, 5] == det[5]]
            if len(same):
                j = np.abs(same[:, :4] - det[:4]).max(1).argmin()
                matched.append((np.abs(same[j, :4] - det[:4]).max(), abs(same[j, 4] - det[4])))
        rows.append({
            "image": name,
            "by_index_box_px": float(np.abs(a[:, :4] - b[:, :4]).max()), "by_index_score": float(np.abs(a[:, 4] - b[:, 4]).max()),
            "class_differs": int((a[:, 5] != b[:, 5]).sum()), "confident": int(conf.sum()),
            "confident_box_px": max((m[0] for m in matched), default=None), "confident_score": max((m[1] for m in matched), default=None),
            "confident_unmatched": int(conf.sum()) - len(matched),
        })
    top = lambda k: max((r[k] for r in rows if r[k] is not None), default=None)
    return {"images": n, "selection": "val2017, seed 0 list (selection.pick)", "threshold_confident": 0.3,
            "max_abs_diff": {k: top(k) for k in ("by_index_box_px", "by_index_score", "confident_box_px", "confident_score")},
            "class_differs_total": sum(r["class_differs"] for r in rows), "confident_unmatched_total": sum(r["confident_unmatched"] for r in rows),
            "per_image": rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=int, default=8, help="val2017 images for the ONNX Runtime check")
    p.add_argument("--sizes", nargs="+", default=list(SIZES), choices=list(SIZES))
    args = p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("CPU only: run with CUDA_VISIBLE_DEVICES= (empty)")

    import onnx
    import onnxruntime
    import ultralytics

    result = {"date": now().isoformat(timespec="seconds"), "ultralytics": ultralytics.__version__, "torch": torch.__version__,
              "onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__, "onnxslim": pkg_version("onnxslim"),
              "weights": WEIGHTS, "weights_sha256": hashlib.sha256((ROOT / WEIGHTS).read_bytes()).hexdigest(),
              "settings": SETTINGS, "exporter": "Ultralytics Exporter.export_onnx -> torch.onnx.export (TorchScript, dynamo=False)",
              "sizes": {}}
    names = {}
    for size in args.sizes:
        path = export(size)
        model, info = describe(path)
        names[size] = [n.name for n in model.graph.node]
        info["onnxruntime_cpu_vs_pytorch_cpu"] = compare(path, size, args.images)
        result["sizes"][tag(size)] = info
        print(tag(size), json.dumps({k: v for k, v in info.items() if k not in ("op_types",)} | {
            "onnxruntime_cpu_vs_pytorch_cpu": {k: v for k, v in info["onnxruntime_cpu_vs_pytorch_cpu"].items() if k != "per_image"}}, indent=1), flush=True)
    if len(names) == 2:
        a, b = names.values()
        result["same_node_names_in_both_sizes"] = a == b
    out = RESULTS_DIR / "D5_export.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(out, ONNX_DIR)


if __name__ == "__main__":
    main()
