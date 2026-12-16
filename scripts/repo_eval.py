"""Run D-FINE's own evaluation (train.py --test-only) on val2017 and record its COCO metrics."""

import argparse
import subprocess
import sys

import numpy as np
import torch

from common import COCO_DIR, DFINE_DIR, RESULTS_DIR, ROOT, append_result, base_row, make_run_id


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True)
    p.add_argument("--config", default="configs/dfine/dfine_hgnetv2_m_coco.yml")
    p.add_argument("--checkpoint", default=str(ROOT / "data/weights/dfine_m_coco.pth"))
    p.add_argument("--eval-batch", type=int, default=64, help="repo default is 64")
    args = p.parse_args()

    run_id = make_run_id(args.experiment, "dfine-m", "fp32", "repo-eval")
    out_dir = ROOT / "data" / "repo_eval" / run_id
    log = RESULTS_DIR / "logs" / f"{run_id}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "train.py", "-c", args.config, "--test-only", "-r", args.checkpoint,
        "--output-dir", str(out_dir), "-u",
        f"val_dataloader.dataset.img_folder={COCO_DIR}/val2017/",
        f"val_dataloader.dataset.ann_file={COCO_DIR}/annotations/instances_val2017.json",
        f"val_dataloader.total_batch_size={args.eval_batch}",
    ]
    with open(log, "w") as f:
        f.write(" ".join(cmd) + "\n")
        f.flush()
        rc = subprocess.run(cmd, cwd=DFINE_DIR, stdout=f, stderr=subprocess.STDOUT).returncode
    row = base_row()
    row.update(run_id=run_id, experiment=args.experiment, model="dfine-m", precision="fp32", eval_batch=args.eval_batch)
    if rc:
        last = log.read_text().strip().splitlines()[-1]
        row.update(status="invalid", note=f"train.py failed: {last}. Log {log.relative_to(ROOT)}")
        append_result(row, RESULTS_DIR / f"{args.experiment}.jsonl")
        raise SystemExit(f"repo eval failed ({rc}), see {log}")

    # precision has shape [iou, recall, class, area, max_dets]; areas are all, small, medium, large
    ev = torch.load(out_dir / "eval.pth", map_location="cpu", weights_only=False)
    prec = np.asarray(ev["precision"])

    def ap(iou=slice(None), area=0):
        v = prec[iou, :, :, area, -1]
        return float(v[v > -1].mean())

    row.update(
        map50_95=ap(), map50=ap(iou=0), ap_small=ap(area=1),
        ap_medium=ap(area=2), ap_large=ap(area=3),
        note=f"D-FINE repo eval (train.py --test-only, faster-coco-eval), log {log.relative_to(ROOT)}",
    )
    append_result(row, RESULTS_DIR / f"{args.experiment}.jsonl")
    print(run_id, row["map50_95"])


if __name__ == "__main__":
    main()
