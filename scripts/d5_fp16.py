# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5: FP16 ONNX models of YOLO26m with ModelOpt AutoCast, in the main environment (ModelOpt is there).

  python scripts/d5_fp16.py            # after d5_export.py and d5_calib.py

640x640    convert_to_mixed_precision with D1's settings (scripts/autocast_fp16.py): keep_io_types, calibrate_per_node,
           CPU provider, data_max and init_max at their defaults, real images: the first 128 of the train2017 seed 0
           list, pre-processed with YOLO26's own steps (d5_calib.py). Not Ultralytics' FP16 recipe, which uses one
           sample image and data_max 65504.
1088x1920  convert_to_f16 with the node list AutoCast kept in FP32 at 640x640, as D2b did for D-FINE.
ModelOpt always gets a temporary copy of the FP32 model, never the shared file.
AutoCast runs ONNX Runtime on the CPU only, so this step uses no GPU. It is heavy CPU work: check the GPU lock first.
Output: engines/D5/yolo26m_<HxW>_fp16.onnx, results/D5_fp16.json
"""

import hashlib
import json
import logging
import re
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path

import onnx

import modelopt
from autocast_fp16 import ReasonLog
from common import RESULTS_DIR, ROOT, now, repo_commit
from d5_yolo import AUTOCAST_IMAGES, CALIB_DIR, SEED, onnx_path, tag
from modelopt.onnx.autocast import convert as ac
from modelopt.onnx.autocast.convert import convert_to_f16
from modelopt.onnx.autocast.logging_config import logger as ac_logger
from modelopt.onnx.autocast.precisionconverter import PrecisionConverter

SETTINGS = {  # scripts/autocast_fp16.py, D1
    "low_precision_type": "fp16", "keep_io_types": True, "calibrate_per_node": True, "providers": ["cpu"],
    "data_max": ac.DEFAULT_DATA_MAX, "init_max": float(ac.DEFAULT_INIT_MAX),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def autocast_640():
    source = onnx_path("640", "fp32")
    calib = CALIB_DIR / f"d5_autocast_yolo26m_{tag('640')}_seed{SEED}_n{AUTOCAST_IMAGES}"
    if len(list(calib.glob("*.npz"))) != AUTOCAST_IMAGES:
        raise SystemExit(f"{calib} is incomplete: run d5_calib.py")
    log = ReasonLog()
    ac_logger.setLevel(logging.INFO)
    ac_logger.addHandler(log)
    lists = {}
    original = PrecisionConverter._filter_unsupported_op_types

    def recording_filter(self, high, low):
        out = original(self, high, low)
        lists["final"], lists["op_types"] = list(out[0]), {n.name: n.op_type for n in self.model.graph.node}
        return out

    PrecisionConverter._filter_unsupported_op_types = recording_filter
    before = sha(source)
    with tempfile.TemporaryDirectory(prefix="d5_fp16_") as tmp:
        copy = shutil.copyfile(source, Path(tmp) / source.name)
        t0 = time.perf_counter()
        model = ac.convert_to_mixed_precision(str(copy), calibration_data=str(calib), **SETTINGS)
        seconds = time.perf_counter() - t0
    if sha(source) != before:
        raise SystemExit("the shared FP32 model changed")
    out = onnx_path("640", "fp16")
    onnx.save(model, out)
    onnx.checker.check_model(str(out))
    kind = lambda r: ("value above data_max" if "reference IO" in r else "initializer above init_max" if "initializer" in r
                      else "no FP16 support" if "no FP16" in r else r)
    nodes = [{"node": n, "op_type": lists["op_types"].get(n), "reason": log.reasons.get(n, "op type or its ONNX schema has no FP16 support")}
             for n in lists["final"]]
    total = len(lists["op_types"])
    return {"method": "convert_to_mixed_precision", "input": str(source.relative_to(ROOT)), "input_sha256": before,
            "output": str(out.relative_to(ROOT)), "output_sha256": sha(out), "settings": SETTINGS,
            "calibration": {"split": "train2017", "seed": SEED, "images": AUTOCAST_IMAGES, "dir": str(calib.relative_to(ROOT)),
                            "preprocessing": "d5_yolo.letterbox, YOLO26 val steps"},
            "seconds": seconds, "nodes_total": total, "nodes_fp32": len(nodes), "nodes_fp16": total - len(nodes),
            "casts_in_output": sum(n.op_type == "Cast" for n in model.graph.node),
            "fp32_by_reason": dict(Counter(kind(n["reason"]) for n in nodes)),
            "fp32_by_op_type": dict(Counter(n["op_type"] for n in nodes).most_common()), "fp32_nodes": nodes}


def f16_1920(nodes):
    source = onnx_path("1920", "fp32")
    names = [n["node"] for n in nodes]
    before = sha(source)
    with tempfile.TemporaryDirectory(prefix="d5_fp16_") as tmp:
        model = onnx.load(shutil.copyfile(source, Path(tmp) / source.name))
    have = {n.name for n in model.graph.node}
    model = convert_to_f16(model, keep_io_types=True, nodes_to_exclude=[f"^{re.escape(n)}$" for n in names])
    if sha(source) != before:
        raise SystemExit("the shared FP32 model changed")
    out = onnx_path("1920", "fp16")
    onnx.save(model, out)
    onnx.checker.check_model(str(out))
    return {"method": "convert_to_f16, keep_io_types, nodes_to_exclude = the FP32 nodes of 640x640 (as D2b)",
            "input": str(source.relative_to(ROOT)), "input_sha256": before, "output": str(out.relative_to(ROOT)),
            "output_sha256": sha(out), "fp32_nodes": len(names), "names_not_in_this_graph": [n for n in names if n not in have]}


def main():
    result = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "modelopt": modelopt.__version__}
    result["640x640"] = autocast_640()
    result["1088x1920"] = f16_1920(result["640x640"]["fp32_nodes"])
    (RESULTS_DIR / "D5_fp16.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "fp32_nodes"} if isinstance(v, dict) else v) for k, v in result.items()}, indent=1))


if __name__ == "__main__":
    main()
