"""EK step 2: do the batch N engines give the result of the batch 1 engines? D2's check (d2_batch.check) with D2's detection rule.

Each of 64 fixed-seed val2017 images goes through the batch N engine (build 1, in batches of N) and through the batch 1 engine (build 1). The batch 1
engine's own second build is compared with its first in the same way, which is the noise floor of two builds of one model.
Rule: a detection with score >= 0.5 of the reference is found again when the other output has one of the same class, IoU >= 0.9 and a score within 0.05.
Rows: results/EK_batch_check.jsonl.

  python scripts/ek_batch_check.py --size 640 --batch 4
"""

import argparse
import json

import numpy as np

import ek_batch
import fp8_run
from common import COCO_DIR, RESULTS_DIR, now, repo_commit


def batch1_engines(config, size):
    if config == "fp8":
        return fp8_run.builds("fp8-fp16", size)
    return fp8_run.reference_builds("fp16" if config == "fp16" else "int8", size)


def run(path, xs, batch):
    import torch

    from pipeline import TrtBackend

    b = TrtBackend(path)
    out = []
    for i in range(0, len(xs), batch):
        with torch.inference_mode():
            logits, boxes = b(torch.stack(xs[i:i + batch]).cuda())
        torch.cuda.synchronize()
        for j in range(batch):
            out.append((logits[j].float().cpu().numpy(), boxes[j].float().cpu().numpy()))
    del b
    return out


def compare(ref, other):
    tot = {"detections_reference": 0, "found_again": 0, "new_detections": 0}
    for (l1, b1), (l2, b2) in zip(ref, other):
        d = ek_batch.detections(l1, b1, l2, b2)
        tot["detections_reference"] += d["detections_batch1"]
        tot["found_again"] += d["found_again"]
        tot["new_detections"] += d["new_detections"]
    return tot


def main():
    from PIL import Image

    from selection import pick

    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, choices=[640, 1920], required=True)
    p.add_argument("--batch", type=int, choices=[4, 8], required=True)
    args = p.parse_args()
    if args.size == 1920:
        from d2b_run import preprocess
    else:
        from pipeline import preprocess
    xs = []
    for n in pick("val2017", 64, 0):
        with Image.open(COCO_DIR / "val2017" / n) as img:
            xs.append(preprocess(img))
    for config in ("fp16", "int8", "fp8"):
        one, two = batch1_engines(config, args.size)[:2]
        many = ek_batch.engine(config, args.size, args.batch, 1)
        ref = run(one, xs, 1)
        row = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "config": config, "size": args.size, "batch": args.batch,
               "images": len(xs), "engine_batchN": many, "engine_batch1": one, "engine_batch1_build2": two,
               "rule": "detection with score >= 0.5 found again: same class, IoU >= 0.9, score within 0.05",
               "batchN_against_batch1": compare(ref, run(many, xs, args.batch)), "batch1_build2_against_batch1": compare(ref, run(two, xs, 1)), "status": "valid"}
        with open(RESULTS_DIR / "EK_batch_check.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row))


if __name__ == "__main__":
    main()
