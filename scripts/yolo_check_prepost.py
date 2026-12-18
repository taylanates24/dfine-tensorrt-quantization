# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""Does yolo_pipeline.py do what Ultralytics' val does with rect=False? Two checks, in .condaenv-yolo:

  pre   every val2017 image through yolo_pipeline.load + preprocess and through Ultralytics' val dataset
        (build_yolo_dataset, mode val, rect=False). Compares the input pixels and the letterbox gains and padding.
        CPU only:  CUDA_VISIBLE_DEVICES= python scripts/yolo_check_prepost.py pre
  post  detections of eval_coco.py --model yolo26m --backend torch against Ultralytics' predictions.json of the same
        weights, head and input. Both come from a GPU run, this comparison is CPU only:
          python scripts/yolo_check_prepost.py post --ours data/detections/<run_id>.json \\
              --reference data/d5a_yolo/runs/nmsfree-square/predictions.json

Ultralytics writes boxes rounded to 3 decimals and scores to 5, and computes x, y of the COCO box as center minus half
the size. Its run used batch 16. Small differences are therefore expected in `post`, the mAP is the main check.
Output: results/yolo_check_prepost_<check>.json
"""

# Ultralytics writes settings to the home folder, sends usage events and installs packages unless the variables of
# scripts/d5a_env.sh are set. Without them, stop before anything else is imported.
import os  # noqa: E402
import sys  # noqa: E402

_wrong = [k for k, v in (("YOLO_OFFLINE", "true"), ("YOLO_AUTOINSTALL", "false"), ("PYTHONNOUSERSITE", "1")) if os.environ.get(k) != v]
_wrong += [k for k in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR") if f"{os.sep}data{os.sep}d5a_yolo{os.sep}" not in os.environ.get(k, "") + os.sep]
if _wrong:
    sys.exit(f"not set as scripts/d5a_env.sh sets them: {', '.join(_wrong)}. Run `source scripts/d5a_env.sh` first.")

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from common import RESULTS_DIR, ROOT, now
from yolo_pipeline import INPUT_SIZE, load, preprocess

DATA = ROOT / "data/d5a_yolo/coco-val.yaml"
CONFIDENT = 0.3  # as compare_outputs.py


def check_pre(args):
    from ultralytics.cfg import get_cfg
    from ultralytics.data import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset

    data = check_det_dataset(str(DATA))
    cfg = get_cfg(overrides={"imgsz": INPUT_SIZE, "rect": False, "task": "detect", "mode": "val"})
    ds = build_yolo_dataset(cfg, data["val"], 16, data, mode="val", rect=False, stride=32)
    n = len(ds) if args.images is None else args.images
    bad_pixels, bad_meta, worst, shapes = [], [], 0, defaultdict(int)
    for i in range(n):
        item = ds[i]
        ref = item["img"]  # uint8 CHW RGB, before the validator's float() / 255
        x, meta = preprocess(load(item["im_file"]))
        ours = (x * 255).round().to(torch.uint8)
        shapes[tuple(ref.shape)] += 1
        if ours.shape != ref.shape or not torch.equal(ours, ref):
            d = int((ours.int() - ref.int()).abs().max()) if ours.shape == ref.shape else -1
            worst = max(worst, d)
            bad_pixels.append({"image": Path(item["im_file"]).name, "max_abs_diff": d})
        # the validator divides on the GPU, we on the CPU: both are one float32 division
        if not torch.equal(x, ref.float() / 255):
            bad_pixels.append({"image": Path(item["im_file"]).name, "float_differs": True})
        (gh, gw), (left, top) = item["ratio_pad"]
        h0, w0 = item["ori_shape"]
        if meta.tolist() != [gh, gw, left, top, w0, h0]:
            bad_meta.append({"image": Path(item["im_file"]).name, "ours": meta.tolist(), "ultralytics": [gh, gw, left, top, w0, h0]})
    return {"images": n, "input_shapes": {str(k): v for k, v in shapes.items()}, "images_with_pixel_difference": len(bad_pixels),
            "max_abs_pixel_difference": worst, "images_with_meta_difference": len(bad_meta), "pixel_differences": bad_pixels[:50],
            "meta_differences": bad_meta[:50]}


def check_post(args):
    ours, ref = (json.loads(Path(p).read_text()) for p in (args.ours, args.reference))
    group = lambda dets: {k: sorted(v, key=lambda d: -d["score"]) for k, v in _by(dets).items()}
    a, b = group(ours), group(ref)
    box, score, confident, unpaired = [], [], [], 0
    for key in a.keys() | b.keys():
        da, db = a.get(key, []), b.get(key, [])
        unpaired += abs(len(da) - len(db))
        if not da or not db:
            continue
        # greedy pairing in our score order with the nearest free reference box: two boxes of almost equal score can
        # swap places between the runs, so pairing by rank alone would compare different objects
        ref_boxes = np.array([y["bbox"] for y in db])
        free = np.ones(len(db), bool)
        for x in da:
            if not free.any():
                break
            dist = np.abs(ref_boxes - np.array(x["bbox"])).max(1)
            dist[~free] = np.inf
            j = int(dist.argmin())
            free[j] = False
            box.append(float(dist[j]))
            score.append(abs(x["score"] - db[j]["score"]))
            confident.append(x["score"] >= CONFIDENT)
    pct = lambda v: {q: float(np.percentile(v, q)) for q in (50, 99, 99.9)} | {"max": float(np.max(v))}
    box, score, confident = np.array(box), np.array(score), np.array(confident)
    per_image = lambda dets: {i: len(v) for i, v in _by(dets, image_only=True).items()}
    ca, cb = per_image(ours), per_image(ref)
    return {"ours": args.ours, "reference": args.reference, "detections": {"ours": len(ours), "reference": len(ref)},
            "images_with_different_count": sum(ca.get(i, 0) != cb.get(i, 0) for i in ca.keys() | cb.keys()),
            "unpaired_detections": unpaired, "pairs": len(box),
            "pairing": "same image and class, greedy in our score order with the nearest free reference box (max abs difference of x, y, w, h)",
            "abs_box_difference_px": pct(box), "abs_score_difference": pct(score),
            f"confident_pairs_score_at_least_{CONFIDENT}": int(confident.sum()),
            "confident_abs_box_difference_px": pct(box[confident]), "confident_abs_score_difference": pct(score[confident])}


def _by(dets, image_only=False):
    out = defaultdict(list)
    for d in dets:
        out[d["image_id"] if image_only else (d["image_id"], d["category_id"])].append(d)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("check", choices=["pre", "post"])
    p.add_argument("--images", type=int, help="pre: only the first N images, for a quick look")
    p.add_argument("--ours")
    p.add_argument("--reference")
    args = p.parse_args()
    result = {"date": now().isoformat(timespec="seconds"), "check": args.check,
              **(check_pre(args) if args.check == "pre" else check_post(args))}
    if args.images is None:
        (RESULTS_DIR / f"yolo_check_prepost_{args.check}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("differences")}, indent=1))


if __name__ == "__main__":
    main()
