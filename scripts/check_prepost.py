"""Compare our pre- and post-processing with D-FINE's own code on val2017 images.

Pre-processing: D-FINE's val dataset and transforms, built from its config, against pipeline.preprocess.
Post-processing: D-FINE's configured postprocessor against pipeline.postprocess, on the same model outputs.
The largest absolute differences go to results/prepost_check_<experiment>.json.
"""

import argparse
import json
import random

import torch
from PIL import Image

from common import COCO_DIR, RESULTS_DIR, base_row, now
from pipeline import COCO_IDS, add_backend_args, load_dfine, postprocess, preprocess


def main():
    p = argparse.ArgumentParser()
    add_backend_args(p)
    p.add_argument("--images", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.images < 100:
        raise SystemExit("use at least 100 images")

    model = load_dfine(args.config, args.checkpoint).cuda()
    from src.core import YAMLConfig  # importable once load_dfine has added D-FINE to the path

    data = {
        "img_folder": f"{COCO_DIR}/val2017/",
        "ann_file": f"{COCO_DIR}/annotations/instances_val2017.json",
    }
    cfg = YAMLConfig(args.config, val_dataloader={"dataset": data})
    dataset, ref_post = cfg.val_dataloader.dataset, cfg.postprocessor.cuda().eval()
    transforms = [str(t) for t in dataset._transforms.transforms]
    picked = sorted(random.Random(args.seed).sample(range(len(dataset)), args.images))

    to_coco = torch.tensor(COCO_IDS, device="cuda")
    worst = {"input": 0.0, "boxes_px": 0.0, "scores": 0.0}
    size_mismatches = label_mismatches = 0
    ids = []
    with torch.inference_mode():
        for i in picked:
            ref_x, target = dataset[i]
            ref_x = ref_x.as_subclass(torch.Tensor)
            ids.append(int(target["image_id"]))
            with Image.open(target["image_path"]) as img:
                size, x = torch.tensor(img.size), preprocess(img)
            size_mismatches += int(not torch.equal(size, target["orig_size"].cpu()))
            worst["input"] = max(worst["input"], (x - ref_x).abs().max().item())

            out = model(x[None].cuda())
            sizes = size[None].cuda()
            # Both get their own copy, so one cannot change the other's input in place.
            ref = ref_post({k: out[k].clone() for k in ("pred_logits", "pred_boxes")}, sizes)[0]
            labels, boxes, scores = postprocess(out["pred_logits"].clone(), out["pred_boxes"].clone(), sizes)
            label_mismatches += int((to_coco[labels[0]] != ref["labels"]).sum())
            worst["boxes_px"] = max(worst["boxes_px"], (boxes[0] - ref["boxes"]).abs().max().item())
            worst["scores"] = max(worst["scores"], (scores[0] - ref["scores"]).abs().max().item())

    env = base_row()
    result = {
        "date": now().isoformat(timespec="seconds"),
        "repo_commit": env["repo_commit"],
        "dfine_commit": env["dfine_commit"],
        "torch": env["torch"],
        "images": args.images,
        "seed": args.seed,
        "dfine_transforms": transforms,
        "max_abs_diff": worst,
        "label_mismatches": label_mismatches,
        "orig_size_mismatches": size_mismatches,
        "detections_compared": args.images * 300,
        "image_ids": ids,
    }
    path = RESULTS_DIR / f"prepost_check_{args.experiment}.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    print({k: v for k, v in result.items() if k != "image_ids"})


if __name__ == "__main__":
    main()
