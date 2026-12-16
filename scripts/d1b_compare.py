"""Compare the raw engine outputs of WSL2 and Windows, saved by d1b_outputs.py. Output: results/D1b_compare.json.

The reference of a configuration is its first WSL build. Every Windows build is compared with it, and so are the
other two WSL builds. The WSL pairs show how far two builds on the same system already differ.
Queries are paired one to one by the smallest difference, as in compare_outputs.py. "Confident" queries have a best
score of at least 0.3 in the reference.
"""

import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import RESULTS_DIR, ROOT, now, repo_commit
from d1b_run import ONNX, builds

CONFIDENT = 0.3
FAR_BOX = 0.01


def load(name):
    return np.load(ROOT / "data/d1b_outputs" / f"{name}.npz")


def compare(a, b):
    la_all, ba_all, lb_all, bb_all = (x.astype(np.float64) for x in (a["logits"], a["boxes"], b["logits"], b["boxes"]))
    images = []
    for name, la, ba, lb, bb in zip(a["images"], la_all, ba_all, lb_all, bb_all):
        cost = np.abs(ba[:, None] - bb[None]).max(-1) + np.abs(la[:, None] - lb[None]).max(-1)
        _, j = linear_sum_assignment(cost)
        conf = 1 / (1 + np.exp(-la.max(-1))) >= CONFIDENT
        dl, db = np.abs(la - lb[j])[conf], np.abs(ba - bb[j])[conf]
        ds = np.abs(1 / (1 + np.exp(-la)) - 1 / (1 + np.exp(-lb[j])))[conf]
        images.append({"image": str(name), "confident_queries": int(conf.sum()),
                       "logits": float(dl.max(initial=0)), "scores": float(ds.max(initial=0)), "boxes": float(db.max(initial=0))})
    top = lambda k: max(i[k] for i in images)
    return {
        "max_confident_logit_diff": top("logits"), "max_confident_score_diff": top("scores"),
        "max_confident_box_diff": top("boxes"),
        "median_image_box_diff": float(np.median([i["boxes"] for i in images])),
        "images_with_box_diff_over_0.01": sum(i["boxes"] > FAR_BOX for i in images),
        "confident_queries": sum(i["confident_queries"] for i in images), "per_image": images,
    }


def main():
    pairs = []
    for precision in ONNX:
        wsl, win = builds(precision, "wsl2"), builds(precision, "windows")
        ref = load(wsl[0])
        for env, names in (("wsl2", wsl[1:]), ("windows", win)):
            for n in names:
                o = load(n)
                if list(o["images"]) != list(ref["images"]):
                    raise SystemExit(f"image order differs: {n}")
                pairs.append({
                    "precision": precision, "env": env, "reference": wsl[0], "engine": n, "images": len(ref["images"]),
                    "images_with_identical_input": int((o["input_sha256"] == ref["input_sha256"]).sum()),
                    "non_finite_values": int(sum((~np.isfinite(x[k])).sum() for x in (ref, o) for k in ("logits", "boxes"))),
                    **compare(ref, o),
                })
                print({k: v for k, v in pairs[-1].items() if k != "per_image"}, flush=True)
    (RESULTS_DIR / "D1b_compare.json").write_text(json.dumps({
        "date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "confident_threshold": CONFIDENT,
        "boxes_unit": "normalized cxcywh, 1.0 is the full image side", "pairs": pairs}, indent=1) + "\n")


if __name__ == "__main__":
    main()
