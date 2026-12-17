"""Compare the raw outputs of two backends on fixed-seed val2017 images.

A side is torch:cuda, torch:cpu, torch-notf32:cuda (cuDNN convolutions without TF32), ort:<file.onnx>
(ONNX Runtime, CPU) or trt:<file.engine>.

The decoder orders its 300 queries by score, so a tiny difference can swap two queries and make an index by
index comparison look bad. Three views are therefore reported:
  by_index            largest absolute difference at the same position
  matched             the same after pairing queries one to one by the smallest difference
  matched_confident   matched, only for queries whose best score in side A is at least --confident
NaN and inf values are counted on both sides. Detection-level effects are measured by eval_coco.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment

from common import COCO_DIR, DFINE_DIR, RESULTS_DIR, base_row, now
from pipeline import OrtBackend, TorchBackend, TrtBackend, preprocess
from selection import pick


def open_side(spec, args):
    kind, _, arg = spec.partition(":")
    if kind in ("torch", "torch-notf32"):
        torch.backends.cudnn.allow_tf32 = kind == "torch"
        b = TorchBackend(args.config, args.checkpoint, arg)
        return lambda x: b(x.to(arg))
    b = {"ort": OrtBackend, "trt": TrtBackend}[kind](arg)
    return b if kind == "ort" else lambda x: b(x.cuda())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True, help="reference side")
    p.add_argument("--b", required=True)
    p.add_argument("--name", required=True, help="output is results/compare_<name>.json unless --out is given")
    p.add_argument("--out", help="output file, instead of results/compare_<name>.json")
    p.add_argument("--images", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--confident", type=float, default=0.3)
    p.add_argument("--config", default=str(DFINE_DIR / "configs/dfine/dfine_hgnetv2_m_coco.yml"))
    p.add_argument("--checkpoint", default="data/weights/dfine_m_coco.pth")
    args = p.parse_args()
    if args.images < 100:
        raise SystemExit("use at least 100 images")

    a, b = open_side(args.a, args), open_side(args.b, args)
    names = pick("val2017", args.images, args.seed)
    rows = []
    bad = {"a_nan": 0, "a_inf": 0, "b_nan": 0, "b_inf": 0}
    peak = {"a_abs_max_logit": 0.0, "b_abs_max_logit": 0.0}
    with torch.inference_mode():
        for n in names:
            with Image.open(COCO_DIR / "val2017" / n) as img:
                x = preprocess(img)[None]
            # float64 copies, so the subtraction adds no rounding of its own
            la, ba = (t[0].cpu().double().numpy() for t in a(x))
            lb, bb = (t[0].cpu().double().numpy() for t in b(x))
            for side, ts in (("a", (la, ba)), ("b", (lb, bb))):
                bad[f"{side}_nan"] += int(sum(np.isnan(t).sum() for t in ts))
                bad[f"{side}_inf"] += int(sum(np.isinf(t).sum() for t in ts))
            row = {"image": n, "finite": bool(all(np.isfinite(t).all() for t in (la, ba, lb, bb)))}
            if row["finite"]:
                peak["a_abs_max_logit"] = max(peak["a_abs_max_logit"], float(np.abs(la).max()))
                peak["b_abs_max_logit"] = max(peak["b_abs_max_logit"], float(np.abs(lb).max()))
                cost = np.abs(ba[:, None] - bb[None]).max(-1) + np.abs(la[:, None] - lb[None]).max(-1)
                _, j = linear_sum_assignment(cost)
                conf = 1 / (1 + np.exp(-la.max(-1))) >= args.confident
                dl, db = np.abs(la - lb[j]), np.abs(ba - bb[j])
                row.update(
                    order_changed=int((j != np.arange(len(j))).sum()),
                    by_index_logits=float(np.abs(la - lb).max()), by_index_boxes=float(np.abs(ba - bb).max()),
                    matched_logits=float(dl.max()), matched_boxes=float(db.max()),
                    confident_queries=int(conf.sum()),
                    confident_logits=float(dl[conf].max()) if conf.any() else 0.0,
                    confident_boxes=float(db[conf].max()) if conf.any() else 0.0,
                )
            rows.append(row)

    ok = [r for r in rows if r["finite"]]
    top = lambda k: max((r[k] for r in ok), default=None)
    env = base_row()
    result = {
        "date": now().isoformat(timespec="seconds"), "a": args.a, "b": args.b,
        "images": args.images, "seed": args.seed,
        **{k: env[k] for k in ("torch", "tensorrt", "modelopt", "repo_commit")},
        "boxes_unit": "normalized cxcywh, 1.0 is the full image side",
        "non_finite_values": bad, "images_with_non_finite": len(rows) - len(ok), **peak,
        "max_abs_diff": {
            "by_index": {"pred_logits": top("by_index_logits"), "pred_boxes": top("by_index_boxes")},
            "matched": {"pred_logits": top("matched_logits"), "pred_boxes": top("matched_boxes")},
            "matched_confident": {"pred_logits": top("confident_logits"), "pred_boxes": top("confident_boxes")},
        },
        "confident_threshold": args.confident,
        "confident_queries": sum(r["confident_queries"] for r in ok),
        "images_with_changed_order": sum(r["order_changed"] > 0 for r in ok),
        "per_image": rows,
    }
    path = Path(args.out) if args.out else RESULTS_DIR / f"compare_{args.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "per_image"}, indent=1))


if __name__ == "__main__":
    main()
