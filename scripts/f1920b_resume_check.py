"""F1920b: the resume test. Compares three short step-1 runs of scripts/f1920_train.py with the same seed:
rt_full1 and rt_full2 (200 iterations each, uninterrupted; their difference is the run-to-run variation from AMP and
cuDNN's non-deterministic kernels) and rt_split (100 iterations, process ends, 100 more resumed from the checkpoint).

Checks: the COCO image ids of every iteration are the same in all three; loss differences per iteration and the largest
difference of the final model and EMA weights, split against full1, beside full2 against full1.
Bound: the split run passes if its image ids are identical and its differences to full1 are at most twice those of full2
to full1 (the resume may add no more than the run-to-run variation does). Result: results/F1920b_resume_check.json.
"""

import csv
import json

import numpy as np
import torch

from common import RESULTS_DIR, ROOT, now, repo_commit


def iters(name):
    with open(RESULTS_DIR / f"F1920b_iters_{name}.csv") as f:
        return list(csv.DictReader(f))


def last_ckpt(name):
    return sorted((ROOT / "checkpoints/F1920" / name).glob("iter_*.pth"))[-1]


def weights(name):
    c = torch.load(last_ckpt(name), map_location="cpu", weights_only=False)
    return c["model"], c["ema"]["module"]


def max_diff(a, b):
    return max(float((a[k].float() - b[k].float()).abs().max()) for k in a if a[k].is_floating_point())


def main():
    runs = {n: iters(n) for n in ("rt_full1", "rt_full2", "rt_split")}
    ref = runs["rt_full1"]
    out = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "iterations": len(ref)}
    for n in ("rt_full2", "rt_split"):
        r = runs[n]
        same_ids = len(r) == len(ref) and all(a["image_ids"] == b["image_ids"] for a, b in zip(ref, r))
        d = np.array([abs(float(a["loss"]) - float(b["loss"])) for a, b in zip(ref, r)])
        rel = np.array([abs(float(a["loss"]) - float(b["loss"])) / float(a["loss"]) for a, b in zip(ref, r)])
        (m1, e1), (m2, e2) = weights("rt_full1"), weights(n)
        out[n] = {"iterations": len(r), "image_ids_identical": same_ids, "first_iter_with_loss_diff": int(np.argmax(d > 0)) if (d > 0).any() else None,
                  "loss_abs_diff_mean_0_99": float(d[:100].mean()), "loss_abs_diff_mean_100_199": float(d[100:].mean()),
                  "loss_rel_diff_mean_100_199": float(rel[100:].mean()), "loss_abs_diff_max": float(d.max()),
                  "mean_loss_100_199": float(np.mean([float(x["loss"]) for x in r[100:]])),
                  "final_model_max_abs_diff": max_diff(m1, m2), "final_ema_max_abs_diff": max_diff(e1, e2)}
    base, split = out["rt_full2"], out["rt_split"]
    keys = ("loss_abs_diff_mean_100_199", "final_model_max_abs_diff", "final_ema_max_abs_diff")
    out["bound"] = "split must have identical image ids and each difference at most 2 x the full2 difference"
    out["passed"] = bool(split["image_ids_identical"] and base["image_ids_identical"]
                         and all(split[k] <= 2 * base[k] + 1e-12 for k in keys))
    (RESULTS_DIR / "F1920b_resume_check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
