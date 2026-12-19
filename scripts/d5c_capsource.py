# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5c: is the low score cap at 1088x1920 a matter of the graph or of the calibration images?

  CUDA_VISIBLE_DEVICES= scripts/gpu_run.sh python scripts/d5c_capsource.py --images 16     (main environment, CPU)

Ultralytics' head splits its top-k selection into 8 groups for format=engine and not for format=onnx (nn/modules/head.py,
get_topk_index, the same in 8.4.242 and main). D5's models come from a format=onnx graph, Ultralytics' own TensorRT export
from a format=engine graph. Here D5's Ultralytics recipe (d5_quantize.options) and D5's calibration images quantize the
FP32 format=engine graph that Ultralytics main exported (data/ultralytics_pr/main_1920/yolo26m.onnx). The same recipe and
images on the format=onnx graph are D5's trial models (results/D5c_caps.json). ModelOpt gets a copy; the model is not kept.
--first puts another image of the same set first: the cap turned out to follow the first image's highest score.
Appends to results/D5c_capsource.jsonl.
"""

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import onnx

from common import RESULTS_DIR, now, repo_commit
from d5_quantize import options
from d5_yolo import CalibReader, calib_files
from d5c_caps import ULTRA, caps
from modelopt.onnx.quantization import quantize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=int, required=True)
    p.add_argument("--first", type=int, default=0, help="index of the image that goes first; the set stays the same")
    args = p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("CPU only: run with CUDA_VISIBLE_DEVICES= (empty)")
    source = ULTRA / "main_1920" / "yolo26m.onnx"
    g = onnx.load(str(source), load_external_data=False).graph
    names = [n.name for n in g.node]
    opts = options("ultralytics", names)
    files = calib_files("1920", args.images)
    files.insert(0, files.pop(args.first))
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="d5c_cap_") as tmp:
        copy = shutil.copyfile(source, Path(tmp) / "model.onnx")
        out = Path(tmp) / "out" / "model.onnx"
        out.parent.mkdir()
        quantize(str(copy), quantize_mode="int8", calibration_data_reader=CalibReader(files, g.input[0].name), output_path=str(out), **opts)
        c = caps(out)
    row = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "graph": "format=engine, Ultralytics main", "recipe": "D5 ultralytics",
           "calibration": "D5 images", "images": args.images, "first_image": files[0].name, "size": "1088x1920", "topk_nodes": sum(n.op_type == "TopK" for n in g.node),
           "score_cap": min(c.values()), "caps": c, "seconds": time.perf_counter() - t0}
    with open(RESULTS_DIR / "D5c_capsource.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row))


if __name__ == "__main__":
    main()
