# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5c: the highest score of the first calibration image, next to the INT8 score cap of the model calibrated with it.

  CUDA_VISIBLE_DEVICES= python scripts/d5c_firstimage.py      (main environment with cv2, CPU, a few seconds)

First images: D5's list (d5_yolo.calib_files) and Ultralytics' own order, torch.randperm(n) with seed 0 over the images
sorted by file name (engine/exporter.py, get_int8_calibration_dataloader), n = 500 at 640x640 and the first 16 files at
1088x1920 (fraction 0.032). The FP32 ONNX models of D5 give the scores. Writes results/D5c_firstimage.json.
"""

import json

import numpy as np
import onnxruntime as ort
import torch

from common import COCO_DIR, RESULTS_DIR, now
from d5_yolo import SIZES, calib_files, letterbox, onnx_path
from selection import pick

if __name__ == "__main__":
    import cv2

    caps = json.loads((RESULTS_DIR / "D5c_caps.json").read_text())["models"]
    cap = lambda source, size, n: next(r["score_cap"] for r in caps if r["source"].startswith(source) and r["size"] == size and r["images"] == n)
    names = sorted(pick("train2017", 500, 0))
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.log_severity_level = 4, 3
    rows = []
    for size, n in (("640", 500), ("1920", 16)):
        s = ort.InferenceSession(str(onnx_path(size, "fp32")), so, providers=["CPUExecutionProvider"])
        top = lambda chw: float(s.run(None, {"images": chw[None].astype(np.float32) / 255})[0][0, :, 4].max())
        tag = "x".join(map(str, SIZES[size]))
        f = calib_files(size, 1)[0]
        rows.append({"source": "D5", "size": tag, "images": 500, "first": f.name, "first_image_highest_score": top(np.load(f)), "score_cap": cap("D5", tag, 500)})
        subset = names[:n]
        first = subset[torch.randperm(n, generator=torch.Generator().manual_seed(0)).tolist()[0]]
        rows.append({"source": "Ultralytics main", "size": tag, "images": n, "first": first,
                     "first_image_highest_score": top(letterbox(cv2.imread(str(COCO_DIR / "train2017" / first)), SIZES[size])[0]), "score_cap": cap("Ultralytics", tag, n)})
    for r in rows:
        print(r)
    (RESULTS_DIR / "D5c_firstimage.json").write_text(json.dumps({"date": now().isoformat(timespec="seconds"), "rows": rows}, indent=1) + "\n")
