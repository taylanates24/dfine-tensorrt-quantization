# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5: the nodes Ultralytics' INT8 recipe keeps out of INT8, mapped onto our ONNX model. CPU only, in .condaenv-yolo.

  source scripts/d5a_env.sh && CUDA_VISIBLE_DEVICES= scripts/d5a_yield.sh python scripts/d5_exclusions.py

Ultralytics 8.4.242 (utils/export/engine.py) passes nodes_to_exclude = [head_output_pattern(graph).pattern] to ModelOpt,
plus RT-DETR's transformer blocks and, on SM 12.1 only, one convolution: neither applies to YOLO26m on an RTX 4080.
Its pattern is applied to the graph Ultralytics itself exports on the way to TensorRT: export_onnx with its defaults,
simplify=True (onnxslim) and opset 18. Ours is exported with simplify=False and opset 19 (d5_export.py), like D-FINE's.
This script exports Ultralytics' graph the same way into a temporary folder, applies the original pattern to both graphs
and maps the nodes by name. It also checks that the copy of the pattern in d5_yolo.py gives the same result.
Output: results/D5_exclusions.json
"""

# Ultralytics writes settings to the home folder, sends usage events and installs packages unless the variables of
# scripts/d5a_env.sh are set. Without them, stop before anything else is imported.
import os  # noqa: E402
import sys  # noqa: E402

_wrong = [k for k, v in (("YOLO_OFFLINE", "true"), ("YOLO_AUTOINSTALL", "false"), ("PYTHONNOUSERSITE", "1")) if os.environ.get(k) != v]
_wrong += [k for k in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR") if f"{os.sep}data{os.sep}d5a_yolo{os.sep}" not in os.environ.get(k, "") + os.sep]
if _wrong:
    sys.exit(f"not set as scripts/d5a_env.sh sets them: {', '.join(_wrong)}. Run `source scripts/d5a_env.sh` first.")

import json  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import onnx  # noqa: E402

from common import RESULTS_DIR, ROOT, now  # noqa: E402
from d5_yolo import SIZES, head_output_pattern, onnx_path, tag  # noqa: E402
from yolo_pipeline import MAX_DET, WEIGHTS  # noqa: E402


def ultralytics_graph(size):
    """The ONNX graph Ultralytics' TensorRT export builds first: format onnx with its default simplify and opset."""
    from ultralytics import YOLO

    with tempfile.TemporaryDirectory(prefix="d5_exclusions_") as tmp:
        weights = shutil.copyfile(ROOT / WEIGHTS, Path(tmp) / Path(WEIGHTS).name)
        made = YOLO(str(weights)).export(format="onnx", imgsz=list(SIZES[size]), nms=False, max_det=MAX_DET, dynamic=False,
                                         half=False, batch=1, device="cpu")  # simplify and opset: Ultralytics' defaults
        return onnx.load(made)


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("CPU only: run with CUDA_VISIBLE_DEVICES= (empty)")
    from ultralytics.utils.export.engine import head_output_pattern as original

    result = {"date": now().isoformat(timespec="seconds"), "sizes": {}}
    for size in SIZES:
        ours = onnx.load(str(onnx_path(size, "fp32")), load_external_data=False).graph
        theirs_model = ultralytics_graph(size)
        theirs = theirs_model.graph
        pattern = original(theirs)
        ops = lambda g: {n.name: n.op_type for n in g.node}
        ours_ops, theirs_ops = ops(ours), ops(theirs)
        excluded_theirs = sorted(n for n in theirs_ops if pattern.match(n))
        excluded_ours = sorted(n for n in ours_ops if original(ours).match(n))
        result["sizes"][tag(size)] = {
            "pattern_on_ultralytics_graph": pattern.pattern, "pattern_on_our_graph": original(ours).pattern,
            "copy_in_d5_yolo_same_pattern": head_output_pattern(list(ours_ops)).pattern == original(ours).pattern,
            "ultralytics_graph": {"nodes": len(theirs_ops), "opset": {o.domain or "ai.onnx": o.version for o in theirs_model.opset_import}},
            "our_graph_nodes": len(ours_ops),
            "excluded_in_ultralytics_graph": [{"node": n, "op_type": theirs_ops[n]} for n in excluded_theirs],
            "excluded_in_our_graph": [{"node": n, "op_type": ours_ops[n]} for n in excluded_ours],
            "mapped_by_name": [n for n in excluded_theirs if n in ours_ops and ours_ops[n] == theirs_ops[n]],
            "not_mapped": [{"node": n, "op_type": theirs_ops[n], "same_name_in_ours": ours_ops.get(n)} for n in excluded_theirs
                           if n not in ours_ops or ours_ops[n] != theirs_ops[n]],
            "only_in_our_exclusion": [n for n in excluded_ours if n not in excluded_theirs],
        }
        r = result["sizes"][tag(size)]
        print(tag(size), {k: (len(v) if isinstance(v, list) else v) for k, v in r.items()}, flush=True)
    (RESULTS_DIR / "D5_exclusions.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
