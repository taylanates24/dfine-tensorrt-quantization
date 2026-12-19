# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5: calibration images for ModelOpt, pre-processed with YOLO26's own steps (d5_yolo.letterbox), CPU only.

  source scripts/d5a_env.sh && scripts/d5a_yield.sh python scripts/d5_calib.py

The images are the first 500 of the train2017 seed 0 list of scripts/selection.py, the list of D2
(results/D2_image_lists/train2017_seed0_n500.json, checked if present). ModelOpt runs in the main environment, which
has no OpenCV, so the pre-processed images are stored here first:
  data/calib/d5_yolo26m_<HxW>_seed0_n500/<i>_<id>.npy          uint8 RGB CHW, INT8 calibration (d5_yolo.CalibReader)
  data/calib/d5_autocast_yolo26m_640x640_seed0_n128/<i>_<id>.npz  float32 (1, 3, 640, 640), AutoCast, as D1's
uint8 is exact: the network input is this array divided by 255. Output record: results/D5_calib.json
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from common import COCO_DIR, RESULTS_DIR, ROOT, now
from d5_yolo import AUTOCAST_IMAGES, CALIB_DIR, CALIB_IMAGES, SEED, SIZES, letterbox, tag
from selection import pick
from yolo_pipeline import load

D2_LIST = ROOT / "results/D2_image_lists/train2017_seed0_n500.json"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", nargs="+", default=list(SIZES), choices=list(SIZES))
    args = p.parse_args()
    names = pick("train2017", CALIB_IMAGES, SEED)
    record = {"date": now().isoformat(timespec="seconds"), "split": "train2017", "seed": SEED, "images": CALIB_IMAGES,
              "list_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(), "dirs": {}}
    for path in (D2_LIST, Path.home() / "projects/dfine-tensorrt-quantization" / D2_LIST.relative_to(ROOT)):
        if path.exists():
            record["same_list_as_D2"] = json.loads(path.read_text())["files"] == names
            break
    for size in args.sizes:
        d = CALIB_DIR / f"d5_yolo26m_{tag(size)}_seed{SEED}_n{CALIB_IMAGES}"
        d.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(names):
            out = d / f"{i:04d}_{name[:-4]}.npy"
            if not out.exists():
                x, _ = letterbox(load(COCO_DIR / "train2017" / name), SIZES[size])
                np.save(out, x)
        files = sorted(d.glob("*.npy"))
        if len(files) != CALIB_IMAGES:
            raise SystemExit(f"{d} holds files that are not in the list")
        record["dirs"][tag(size)] = {"dir": str(d.relative_to(ROOT)), "files": len(files), "shape": list(np.load(files[0]).shape)}
        print(tag(size), record["dirs"][tag(size)], flush=True)
        if size == "640":
            a = CALIB_DIR / f"d5_autocast_yolo26m_{tag(size)}_seed{SEED}_n{AUTOCAST_IMAGES}"
            a.mkdir(parents=True, exist_ok=True)
            for f in files[:AUTOCAST_IMAGES]:
                out = a / f"{f.stem}.npz"
                if not out.exists():
                    np.savez(out, images=np.load(f).astype(np.float32)[None] / 255.0)
            record["autocast_dir"] = {"dir": str(a.relative_to(ROOT)), "files": len(list(a.glob("*.npz")))}
    (RESULTS_DIR / "D5_calib.json").write_text(json.dumps(record | {"files": names}, indent=1) + "\n")
    print({k: v for k, v in record.items()})


if __name__ == "__main__":
    main()
