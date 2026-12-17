"""Is a batch N model itself right? ONNX Runtime (CUDA, no graph optimizations) with the batch N model against ONNX
Runtime with the batch 1 model, on the first val2017 images of the fixed-seed list. Prints detections with score >= 0.5."""

import argparse

import numpy as np
import torch
from PIL import Image

from common import COCO_DIR
from d2_diag import Ort
from pipeline import TrtBackend, postprocess, preprocess
from selection import pick


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--one", required=True)
    p.add_argument("--many", required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--engine", help="batch N engine")
    args = p.parse_args()
    xs = [preprocess(Image.open(COCO_DIR / "val2017" / n)) for n in pick("val2017", args.batch, 0)]
    one, many = Ort(args.one, []), Ort(args.many, [])
    x = torch.stack(xs)
    a = [one(i[None].contiguous()) for i in xs]
    sides = {"batch N model in ONNX Runtime": many(x)}
    if args.engine:
        l, b = TrtBackend(args.engine)(x.cuda())
        torch.cuda.synchronize()
        sides["batch N engine"] = {"pred_logits": l, "pred_boxes": b}
    n = lambda l, b: int((postprocess(l[None].float(), b[None].float(), torch.tensor([[640, 640]], device=l.device))[2][0] >= 0.5).sum())
    print("batch 1 model in ONNX Runtime:", [n(r["pred_logits"][0], r["pred_boxes"][0]) for r in a])
    for k, s in sides.items():
        print(k + ":", [n(s["pred_logits"][i], s["pred_boxes"][i]) for i in range(args.batch)],
              "largest score per image", np.round([float(s["pred_logits"][i].sigmoid().max()) for i in range(args.batch)], 3).tolist())


if __name__ == "__main__":
    main()
