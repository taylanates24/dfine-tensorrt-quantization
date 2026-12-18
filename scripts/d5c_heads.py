# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5c: which nodes the head exclusion patterns match in the other YOLO26 heads, and where ModelOpt then puts Q/DQ. No
trained weights, no TensorRT build, no evaluation.

  CUDA_VISIBLE_DEVICES= scripts/d5_locked.sh python scripts/d5c_heads.py data/ultralytics_pr/heads*/*.onnx   (main env)

The ONNX files are YOLO26n models built from Ultralytics main's yaml files (detect, seg, pose, obb, cls) with random
weights and exported on the CPU (format=onnx, simplify=True): heads/ with the default nms=None (external NMS, no top-k
in the graph), heads_e2e/ with nms=False (the NMS-free end-to-end head with TopK). Patterns, with head = the last
/model.N/ of the graph, as Ultralytics' head_output_pattern finds it:
  original  head_output_pattern on main: .*/model\\.{head}/((?!.*/conv/).*/Conv(Transpose)?$|dfl/)
  pr27775   the entry #27775 added to nodes_to_exclude: .*/one2one_cv3\\.
  wide      original plus [^/]+$, every node directly under /model.{head}/
  narrow    .*/model\\.{head}/(TopK|Flatten)(_\\d+)?$, the nodes whose inputs get the score path's Q/DQ in YOLO26m
For each model: the nodes each pattern matches beyond original and pr27775, with their op types, and which of those op
types ModelOpt quantizes by default (ONNX Runtime's QDQ and QLinear registries, as modelopt/onnx/quantization/ort_utils.py).
Then where ModelOpt actually puts Q/DQ: each model is quantized with Ultralytics main's INT8 settings (calibration_eps cpu,
high_precision_dtype fp16, entropy) and three exclusion lists: main (original + pr27775), main + narrow, main + wide. The
calibration data are 8 random inputs: Q/DQ placement does not depend on the data or the weights, only the scales do, and
the scales are not used. The tensors whose Q/DQ differ from main are listed. Writes results/D5c_heads.json.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import onnx
from onnxruntime.quantization.registry import QDQRegistry, QLinearOpsRegistry

from common import RESULTS_DIR, now

QUANTIZED_BY_DEFAULT = set(QDQRegistry) | set(QLinearOpsRegistry)


def patterns(names):
    head = max((int(m[1]) for n in names if (m := re.search(r"/model\.(\d+)/", n))), default=-1)
    return head, {"original": rf".*/model\.{head}/((?!.*/conv/).*/Conv(Transpose)?$|dfl/)", "pr27775": r".*/one2one_cv3\.",
                  "wide": rf".*/model\.{head}/((?!.*/conv/).*/Conv(Transpose)?$|dfl/|[^/]+$)",
                  "narrow": rf".*/model\.{head}/(TopK|Flatten)(_\d+)?$"}


def placement(path, excludes):
    """Tensor -> readers of its DequantizeLinear, after ModelOpt with these nodes_to_exclude."""
    import shutil
    import tempfile

    import numpy as np
    from modelopt.onnx.quantization import quantize

    m = onnx.load(path, load_external_data=False)
    inp = m.graph.input[0]
    shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    rng = np.random.default_rng(0)
    data = {inp.name: rng.random((8, *shape[1:]), dtype=np.float32)}
    with tempfile.TemporaryDirectory(prefix="d5c_heads_") as tmp:
        copy = shutil.copyfile(path, Path(tmp) / "model.onnx")
        out = Path(tmp) / "out" / "model.int8.onnx"
        out.parent.mkdir()
        quantize(str(copy), quantize_mode="int8", calibration_data=data, calibration_method="entropy", calibration_eps=["cpu"],
                 high_precision_dtype="fp16", nodes_to_exclude=excludes, output_path=str(out))
        q = onnx.load(str(out)).graph
    readers = {}
    for n in q.node:
        for i in n.input:
            readers.setdefault(i, []).append(n)
    res = {}
    for n in q.node:
        if n.op_type == "QuantizeLinear":
            for dq in readers.get(n.output[0], []):
                res[n.input[0]] = sorted(r.name for r in readers.get(dq.output[0], []))
    return res


def main():
    rows = []
    for path in sys.argv[1:]:
        g = onnx.load(path, load_external_data=False).graph
        op = {n.name: n.op_type for n in g.node}
        head, pats = patterns(list(op))
        match = {k: {n for n in op if re.match(p, n)} for k, p in pats.items()}
        base = match["original"] | match["pr27775"]
        row = {"model": f"{Path(path).parent.name}/{Path(path).name}", "end_to_end": any(n.op_type == "TopK" for n in g.node), "head_index": head, "nodes": len(op), "patterns": pats, "matched": {k: len(v) for k, v in match.items()}}
        for k in ("wide", "narrow"):
            extra = sorted(match[k] - base)
            row[f"{k}_extra"] = [{"node": n, "op": op[n], "quantized_by_default": op[n] in QUANTIZED_BY_DEFAULT} for n in extra]
            row[f"{k}_extra_ops"] = dict(Counter(op[n] for n in extra).most_common())
            row[f"{k}_extra_quantizable_ops"] = sorted({op[n] for n in extra if op[n] in QUANTIZED_BY_DEFAULT})
        main_list = [pats["original"], pats["pr27775"]]
        q = {k: placement(path, main_list + extra) for k, extra in (("main", []), ("main+narrow", [pats["narrow"]]), ("main+wide", [pats["wide"]]))}
        row["qdq_pairs"] = {k: len(v) for k, v in q.items()}
        for k in ("main+narrow", "main+wide"):
            row[f"{k}_qdq_removed"] = {t: q["main"][t] for t in sorted(set(q["main"]) - set(q[k]))}
            row[f"{k}_qdq_added"] = sorted(set(q[k]) - set(q["main"]))
        print("   Q/DQ:", row["qdq_pairs"], "narrow removes", list(row["main+narrow_qdq_removed"]), "wide removes", list(row["main+wide_qdq_removed"]))
        rows.append(row)
        print(row["model"], head, row["matched"], "wide quantizable:", row["wide_extra_quantizable_ops"], "narrow:",
              [x["node"] for x in row["narrow_extra"]])
    (RESULTS_DIR / "D5c_heads.json").write_text(json.dumps({"date": now().isoformat(timespec="seconds"), "models": rows,
                                                             "quantized_by_default": sorted(QUANTIZED_BY_DEFAULT)}, indent=1) + "\n")


if __name__ == "__main__":
    main()
