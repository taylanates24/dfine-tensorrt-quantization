# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5b: a wider version of Ultralytics' head exclusion pattern, checked with ModelOpt. Main environment, CPU.

  CUDA_VISIBLE_DEVICES= scripts/d5_locked.sh python scripts/d5b_pattern.py

Ultralytics 8.4.242 (utils/export/engine.py, head_output_pattern) keeps the head's bare convolutions and DFL in float:
  .*/model\\.{head}/((?!.*/conv/).*/Conv(Transpose)?$|dfl/)
nodes_to_exclude works on nodes: an excluded node gets no Q/DQ on its inputs. YOLO26m's score path gets its Q/DQ on the
inputs of /model.23/TopK, /model.23/Flatten and /model.23/TopK_1, which the pattern does not match (D5b report). Candidate:
  wide    the same plus every node directly under /model.{head}/ ([^/]+$): the head's decoding and top-k selection,
          which runs after its last convolutions and has no weights
For each pattern: the nodes it matches, and the Q/DQ that ModelOpt places with it, Ultralytics' recipe (calibration_eps
cpu, high_precision_dtype fp16, entropy) on the first 16 calibration images at 640x640. Where Q/DQ goes does not depend
on the calibration data, only the scales do, so 16 images are enough to compare placement; nothing here is measured.
ModelOpt gets a temporary copy. The models are not kept. Writes results/D5b_pattern.json.
"""

import json
import re
import shutil
import tempfile
import time
from pathlib import Path

import onnx

import modelopt
from common import RESULTS_DIR, now, repo_commit
from d5_quantize import options
from d5_yolo import CalibReader, calib_files, head_output_pattern, onnx_path
from modelopt.onnx.quantization import quantize

IMAGES = 16


def patterns(names):
    original = head_output_pattern(names).pattern
    head = re.search(r"model\\\.(\d+)", original)[1]
    wide = rf".*/model\.{head}/((?!.*/conv/).*/Conv(Transpose)?$|dfl/|[^/]+$)"
    return {"original": original, "wide": wide}


def qdq(model):
    g = model.graph
    readers = {}
    for n in g.node:
        for i in n.input:
            readers.setdefault(i, []).append(n)
    out = {}
    for q in (n for n in g.node if n.op_type == "QuantizeLinear"):
        for dq in readers.get(q.output[0], []):
            out[q.input[0]] = sorted({r.name for r in readers.get(dq.output[0], [])})
    return out


def main():
    import os

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("CPU only: run with CUDA_VISIBLE_DEVICES= (empty)")
    source = onnx_path("640", "fp32")
    names = [n.name for n in onnx.load(str(source), load_external_data=False).graph.node]
    files = calib_files("640", IMAGES)
    row = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "modelopt": modelopt.__version__,
           "model": str(source.name), "calibration_images": IMAGES, "patterns": {}}
    found = {}
    for key, pat in patterns(names).items():
        opts = options("ultralytics", names) | {"nodes_to_exclude": [pat]}
        matched = [n for n in names if re.match(pat, n)]
        with tempfile.TemporaryDirectory(prefix="d5b_pattern_") as tmp:
            copy = shutil.copyfile(source, Path(tmp) / source.name)
            out = Path(tmp) / "out" / "model.onnx"
            out.parent.mkdir()
            t0 = time.perf_counter()
            quantize(str(copy), quantize_mode="int8", calibration_data_reader=CalibReader(files), output_path=str(out), **opts)
            seconds = time.perf_counter() - t0
            found[key] = qdq(onnx.load(str(out)))
        head = {t: r for t, r in found[key].items() if t.startswith("/model.23/") and "cv" not in t.split("/")[2]}
        row["patterns"][key] = {"pattern": pat, "matched_nodes": matched, "matched_count": len(matched),
                                "qdq_pairs": len(found[key]), "head_decode_qdq": head, "seconds": seconds}
        print(key, pat, len(matched), len(found[key]), head)
    a, b = set(found["original"]), set(found["wide"])
    row["only_with_original"] = sorted(a - b)
    row["only_with_wide"] = sorted(b - a)
    row["wide_matches_minus_original"] = sorted(set(row["patterns"]["wide"]["matched_nodes"]) - set(row["patterns"]["original"]["matched_nodes"]))
    (RESULTS_DIR / "D5b_pattern.json").write_text(json.dumps(row, indent=1) + "\n")
    print(json.dumps({k: row[k] for k in ("only_with_original", "only_with_wide")}, indent=1))


if __name__ == "__main__":
    main()
