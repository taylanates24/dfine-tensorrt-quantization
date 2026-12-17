"""COCO val2017 accuracy with pycocotools, for any backend and model (--model, see pipeline.py)."""

import argparse
import json
import sys

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from common import COCO_DIR, RESULTS_DIR, append_result, base_row, make_run_id
# preprocess and postprocess: D-FINE's steps, looked up in this module when called (model_functions)
from pipeline import (
    add_backend_args, backend_note, engine_fields, engine_info, make_backend, model_functions, model_spec, postprocess,
    preprocess, run_kind,
)


class ValSet(torch.utils.data.Dataset):
    def __init__(self, coco, load, prepare):
        self.items = [(i, coco.imgs[i]["file_name"]) for i in sorted(coco.imgs)]
        self.load, self.prepare = load, prepare

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        image_id, name = self.items[i]
        x, meta = self.prepare(self.load(COCO_DIR / "val2017" / name))
        return image_id, meta, x


def main():
    p = argparse.ArgumentParser()
    add_backend_args(p)
    p.add_argument("--eval-batch", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--final", action="store_true", help="allow builds 2 and 3, for the final configurations of a phase")
    p.add_argument("--out", default=None, help="results file, default results/<experiment>.jsonl")
    args = p.parse_args()

    build = engine_fields(args)
    if engine_info(args).get("build_index", 1) > 1 and not args.final:
        raise SystemExit("mAP is measured on build 1 only, use --final for a phase's final configurations")

    spec = model_spec(args.model)
    load, prepare, decode = model_functions(spec, sys.modules[__name__])
    coco = COCO(str(COCO_DIR / "annotations/instances_val2017.json"))
    data = ValSet(coco, load, prepare)
    if len(data) != 5000:
        raise SystemExit(f"expected 5000 val images, found {len(data)}")
    loader = torch.utils.data.DataLoader(data, batch_size=args.eval_batch, num_workers=args.workers)

    backend = make_backend(args)
    dets = []
    with torch.inference_mode():
        for n, (ids, metas, images) in enumerate(loader):
            labels, boxes, scores = decode(backend(images.cuda()), metas.cuda())
            boxes[..., 2:] -= boxes[..., :2]  # xyxy -> xywh
            for i, lab, box, sco in zip(ids.tolist(), labels.tolist(), boxes.tolist(), scores.tolist()):
                dets += [
                    {"image_id": i, "category_id": spec.class_ids[c], "bbox": b, "score": s}
                    for c, b, s in zip(lab, box, sco)
                    if spec.min_score is None or s > spec.min_score
                ]
            if n % 500 == 0:
                print(f"{n}/{len(loader)}", flush=True)

    run_id = make_run_id(args.experiment, args.model, args.precision, run_kind(args, "eval"))
    det_path = COCO_DIR.parent / "detections" / f"{run_id}.json"
    det_path.parent.mkdir(exist_ok=True)
    det_path.write_text(json.dumps(dets))

    ev = COCOeval(coco, coco.loadRes(dets), "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    row = base_row()
    row.update(
        **build, run_id=run_id, experiment=args.experiment, model=args.model, precision=args.precision,
        tf32=args.tf32, eval_batch=args.eval_batch, map50_95=ev.stats[0], map50=ev.stats[1], ap_small=ev.stats[3],
        ap_medium=ev.stats[4], ap_large=ev.stats[5],
        note=f"pycocotools, val2017 full. {backend_note(args)}{args.note}".strip(),
    )
    append_result(row, args.out or RESULTS_DIR / f"{args.experiment}.jsonl")
    print(run_id)


if __name__ == "__main__":
    main()
