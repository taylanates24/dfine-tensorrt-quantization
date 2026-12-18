"""F1920a: COCO val2017 mAP of D-FINE-M at 1920x1088 in PyTorch (FP32), before and after the short fine-tunes.

Model: configs/f1920/dfine_m_1920_eval.yml (upstream's M configuration with eval_spatial_size 1088 x 1920; anchors and
position embedding built for this size), deploy graph, as pipeline.TorchBackend. Weights: the EMA weights of a checkpoint
(upstream's layout), size-dependent buffers kept as built. Pre-processing: D2b's plain resize to 1920x1088
(d2b_run.preprocess), the same as at training time. Post-processing and scoring: the shared eval_coco.py and pycocotools.

  full    all 5000 images with the shared eval_coco.py (--backend torch), rows in results/F1920a.jsonl
  subset  the fixed 500-image subset (selection.pick("val2017", 500, 0), the list in results/F1920a_subset_images.json),
          eval_coco's loop and COCOeval restricted to these image ids, rows in results/F1920a_subset.jsonl
"""

import argparse
import os
import hashlib
import json
import sys
from pathlib import Path

import torch

import pipeline
from common import COCO_DIR, RESULTS_DIR, ROOT, now, repo_commit

EVAL_CONFIG = ROOT / "configs" / "f1920" / "dfine_m_1920_eval.yml"
WEIGHTS = ROOT / "data" / "weights" / "dfine_m_coco.pth"
SUBSET = RESULTS_DIR / "F1920a_subset_images.json"


def load_dfine(config, checkpoint=None, deploy=True):
    """pipeline.load_dfine, with the decoder's size-dependent buffers built for 1088 x 1920 instead of loaded."""
    from f1920a_train import load_weights

    sys.path.insert(0, str(ROOT / "third_party" / "D-FINE"))
    from src.core import YAMLConfig

    cfg = YAMLConfig(str(config))
    model = cfg.model
    load_weights(model, checkpoint)
    return (model.deploy() if deploy else model).eval()


def use_1920(*modules):
    import d4_run

    pipeline.load_dfine = load_dfine
    d4_run.use_1920_preprocess(*modules)


def full(args):
    import eval_coco

    use_1920(eval_coco)
    sys.argv = ["eval_coco.py", "--backend", "torch", "--config", str(EVAL_CONFIG), "--checkpoint", args.weights,
                "--experiment", "F1920a", "--note", f"D-FINE-M at 1920x1088, weights {Path(args.weights).name}. {args.note}"]
    eval_coco.main()


def subset(args):
    import eval_coco
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    from selection import pick

    use_1920(eval_coco)
    names = pick("val2017", 500, 0)
    if SUBSET.exists():
        if json.loads(SUBSET.read_text())["files"] != names:
            raise SystemExit("the subset list changed")
    else:
        SUBSET.write_text(json.dumps({"split": "val2017", "seed": 0, "n": 500, "method": "selection.pick", "files": names}, indent=1) + "\n")
    coco = COCO(str(COCO_DIR / "annotations/instances_val2017.json"))
    ids = sorted(i for i, im in coco.imgs.items() if im["file_name"] in set(names))
    spec = pipeline.model_spec("dfine-m")
    load, prepare, decode = pipeline.model_functions(spec, eval_coco)
    data = eval_coco.ValSet(coco, load, prepare)
    data.items = [(i, coco.imgs[i]["file_name"]) for i in ids]
    loader = torch.utils.data.DataLoader(data, batch_size=1, num_workers=8)
    backend = pipeline.TorchBackend(str(EVAL_CONFIG), args.weights)
    dets = []
    with torch.inference_mode():
        for image_ids, metas, images in loader:
            labels, boxes, scores = decode(backend(images.cuda()), metas.cuda())
            boxes[..., 2:] -= boxes[..., :2]
            for i, lab, box, sco in zip(image_ids.tolist(), labels.tolist(), boxes.tolist(), scores.tolist()):
                dets += [{"image_id": i, "category_id": spec.class_ids[c], "bbox": b, "score": s} for c, b, s in zip(lab, box, sco)]
    ev = COCOeval(coco, coco.loadRes(dets), "bbox")
    ev.params.imgIds = ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    row = {"run_id": f"F1920a_subset_{args.label}_{now():%Y%m%d-%H%M%S}", "date": now().isoformat(timespec="seconds"),
           "repo_commit": repo_commit(), "experiment": "F1920a", "label": args.label, "weights": os.path.relpath(args.weights, ROOT),
           "weights_sha256": hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(), "images": len(ids),
           "subset": str(SUBSET.relative_to(ROOT)), "backend": "torch fp32, deploy graph", "config": str(EVAL_CONFIG.relative_to(ROOT)),
           "map50_95": ev.stats[0], "map50": ev.stats[1], "ap_small": ev.stats[3], "ap_medium": ev.stats[4], "ap_large": ev.stats[5],
           "status": "valid", "note": args.note}
    with open(RESULTS_DIR / "F1920a_subset.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(row["run_id"], row["map50_95"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["full", "subset"])
    p.add_argument("--weights", default=str(WEIGHTS))
    p.add_argument("--label", default="before")
    p.add_argument("--note", default="")
    args = p.parse_args()
    {"full": full, "subset": subset}[args.cmd](args)


if __name__ == "__main__":
    main()
