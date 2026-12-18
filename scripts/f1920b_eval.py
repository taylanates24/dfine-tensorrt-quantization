"""F1920b: val2017 mAP at 1920x1088 of the EMA weights of a checkpoint, with F1920a's method (scripts/f1920a_eval.py:
PyTorch FP32, deploy graph, configs/f1920/dfine_m_1920_eval.yml, D2b's plain resize, the shared eval_coco.py).

  full    all 5000 images, rows in results/F1920b.jsonl
  subset  F1920a's fixed 500-image subset (results/F1920a_subset_images.json), rows in results/F1920b_subset.jsonl
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

import pipeline
from common import COCO_DIR, RESULTS_DIR, ROOT, now, repo_commit
from f1920a_eval import EVAL_CONFIG, SUBSET
from f1920a_eval import use_1920 as _use_1920

SIZE_KEYS = ("decoder.anchors", "decoder.valid_mask")


def load_dfine(config, checkpoint=None, deploy=True):
    """f1920a_eval.load_dfine for F1920b checkpoints, which also hold optimizer and random states (weights_only=False).
    EMA weights; size-dependent buffers as built; only num_batches_tracked of the BatchNorm layers may be missing
    (the trained model has FrozenBatchNorm2d in the backbone)."""
    sys.path.insert(0, str(ROOT / "third_party" / "D-FINE"))
    from src.core import YAMLConfig

    model = YAMLConfig(str(config)).model
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
    own = model.state_dict()
    drop = [k for k, v in state.items() if k in own and own[k].shape != v.shape]
    if set(drop) - set(SIZE_KEYS):
        raise SystemExit(f"weights of another size: {drop}")
    result = model.load_state_dict({k: v for k, v in state.items() if k not in drop}, strict=False)
    extra = [k for k in result.missing_keys if k not in SIZE_KEYS and not k.endswith("num_batches_tracked")]
    if extra or result.unexpected_keys:
        raise SystemExit(f"checkpoint does not fit: missing {extra}, unexpected {result.unexpected_keys}")
    return (model.deploy() if deploy else model).eval()


def use_1920(*modules):
    _use_1920(*modules)
    pipeline.load_dfine = load_dfine


def full(args):
    import eval_coco

    use_1920(eval_coco)
    sys.argv = ["eval_coco.py", "--backend", "torch", "--config", str(EVAL_CONFIG), "--checkpoint", args.weights,
                "--experiment", "F1920b", "--note", f"D-FINE-M at 1920x1088, EMA weights of {os.path.relpath(args.weights, ROOT)}. {args.note}"]
    eval_coco.main()


def subset(args):
    import eval_coco
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    use_1920(eval_coco)
    names = set(json.loads(SUBSET.read_text())["files"])
    coco = COCO(str(COCO_DIR / "annotations/instances_val2017.json"))
    ids = sorted(i for i, im in coco.imgs.items() if im["file_name"] in names)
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
    ck = torch.load(args.weights, map_location="cpu", weights_only=False)
    row = {"run_id": f"F1920b_subset_{args.label}_{now():%Y%m%d-%H%M%S}", "date": now().isoformat(timespec="seconds"),
           "repo_commit": repo_commit(), "experiment": "F1920b", "label": args.label, "weights": os.path.relpath(args.weights, ROOT),
           "stage": ck.get("stage"), "global_iter": ck.get("global_iter"), "images": len(ids), "subset": os.path.relpath(SUBSET, ROOT),
           "backend": "torch fp32, deploy graph, EMA weights", "map50_95": ev.stats[0], "map50": ev.stats[1], "ap_small": ev.stats[3],
           "ap_medium": ev.stats[4], "ap_large": ev.stats[5], "status": "valid", "note": args.note}
    with open(RESULTS_DIR / "F1920b_subset.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(row["run_id"], row["map50_95"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["full", "subset"])
    p.add_argument("--weights", required=True)
    p.add_argument("--label", default="")
    p.add_argument("--note", default="")
    args = p.parse_args()
    {"full": full, "subset": subset}[args.cmd](args)


if __name__ == "__main__":
    main()
