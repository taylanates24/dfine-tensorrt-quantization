# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""YOLO26m PyTorch FP32 accuracy on COCO val2017, both published paths. Accuracy only, no latency.

  source scripts/d5a_env.sh && scripts/gpu_run.sh python scripts/d5a_eval.py

YOLO26 has two heads and Ultralytics publishes one mAP for each:
  nms      one-to-many head with NMS, the default of `yolo detect val`
  nmsfree  one-to-one head, `nms=False`, called "e2e" in the model table
For each head, one inference run gives two results rows from the same predictions.json:
  ultralytics-val   the numbers of Ultralytics' own val, which scores the file with faster-coco-eval
  coco-eval         pycocotools on the same file and data/coco/annotations/instances_val2017.json, as in eval_coco.py
Each head runs with two input geometries:
  rect    rect=True, the default of `yolo detect val` and so the published setting. Every batch gets the smallest padded
          shape that fits its images, so the input is not 640x640
  square  rect=False, every image is padded to 640x640. A TensorRT engine with a fixed input needs this one
All other settings are the defaults of `yolo detect val`.
"""

# Ultralytics writes settings to the home folder, sends usage events and installs packages unless the variables of
# scripts/d5a_env.sh are set. Without them, stop before anything else is imported.
import os  # noqa: E402
import sys  # noqa: E402

_wrong = [k for k, v in (("YOLO_OFFLINE", "true"), ("YOLO_AUTOINSTALL", "false"), ("PYTHONNOUSERSITE", "1")) if os.environ.get(k) != v]
_wrong += [k for k in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR") if f"{os.sep}data{os.sep}d5a_yolo{os.sep}" not in os.environ.get(k, "") + os.sep]
if _wrong:
    sys.exit(f"not set as scripts/d5a_env.sh sets them: {', '.join(_wrong)}. Run `source scripts/d5a_env.sh` first.")

import argparse
import hashlib
import json
import math
import shutil

import torch
import ultralytics
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO
from ultralytics.data.converter import coco80_to_coco91_class
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import SETTINGS
from ultralytics.utils.events import events

from common import COCO_DIR, RESULTS_DIR, ROOT, append_result, base_row, make_run_id, torch_tf32_settings
from pipeline import COCO_IDS

WEIGHTS = ROOT / "data/weights/yolo26m.pt"
WORK = ROOT / "data/d5a_yolo"
PUBLISHED = {"nms": 53.1, "nmsfree": 52.5}  # README and docs of v8.4.242, see docs/baseline_yolo26.md
LIMIT = 0.2  # points
NAMES = {"map50_95": "mAP50-95", "map50": "mAP50", "ap_small": "mAP_small", "ap_medium": "mAP_medium", "ap_large": "mAP_large"}


class Validator(DetectionValidator):
    """Keeps the final statistics, which model.val() does not return."""

    final, used = None, None

    def eval_json(self, stats):
        # Without faster-coco-eval, Ultralytics only logs a warning and keeps the AP of its own metric code. The values are
        # blanked first, so that a result which is not a COCO evaluation can never be written down as one.
        keys = [f"metrics/{v}(B)" for v in NAMES.values()]
        Validator.final = super().eval_json(stats | dict.fromkeys(keys, math.nan))
        if any(math.isnan(Validator.final[k]) for k in keys):
            raise SystemExit("the COCO evaluation inside Ultralytics did not run, see the warning above")
        Validator.used = {k: getattr(self.args, k) for k in ("imgsz", "batch", "conf", "iou", "max_det", "nms", "rect", "quantize",
                                                             "agnostic_nms", "single_cls", "augment")}
        Validator.used |= {"end2end": self.end2end, "images": self.seen, "device": str(self.device)}
        return Validator.final


def describe(path):
    """Facts for docs/baseline_yolo26.md, from the loaded model."""
    out = {"ultralytics": ultralytics.__version__, "weights_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    x = torch.zeros(1, 3, 640, 640)
    for head, end2end in (("nms", False), ("nmsfree", True)):
        model = YOLO(str(path)).model.eval()
        out["parameters_unfused"] = sum(p.numel() for p in model.parameters())
        model.end2end = end2end
        with torch.inference_mode():
            y = model(x)[0]
        fused = model.fuse(verbose=False)
        out[head] = {"raw_output_shape": list(y.shape), "parameters_fused": sum(p.numel() for p in fused.parameters())}
    detect = model.model[-1]
    out |= {"head": type(detect).__name__, "reg_max": detect.reg_max, "max_det": detect.max_det, "strides": detect.stride.tolist(),
            "dtype": str(next(model.parameters()).dtype),
            "class_ids_equal_pipeline_COCO_IDS": coco80_to_coco91_class() == COCO_IDS,
            "class_names": model.names}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()
    SETTINGS.update(sync=False)
    if events.enabled:
        raise SystemExit("Ultralytics usage events are on, source scripts/d5a_env.sh first")

    facts = describe(WEIGHTS)
    (RESULTS_DIR / "D5a_model.json").write_text(json.dumps(facts, indent=1) + "\n")
    coco = COCO(str(COCO_DIR / "annotations/instances_val2017.json"))
    for head, nms, rect in (("nms", None, True), ("nmsfree", False, True), ("nms", None, False), ("nmsfree", False, False)):
        name = f"{head}-{'rect' if rect else 'square'}"
        out_dir = WORK / "runs" / name
        shutil.rmtree(out_dir, ignore_errors=True)  # only this script writes here, kept copies are in data/detections
        Validator.final = None
        YOLO(str(WEIGHTS)).val(validator=Validator, data=str(WORK / "coco-val.yaml"), imgsz=640, batch=args.batch, device=0, nms=nms, rect=rect,
                               save_json=True, plots=False, project=str(out_dir.parent), name=name)
        used = Validator.used
        if used["images"] != 5000 or used["end2end"] != (head == "nmsfree") or used["quantize"] is not None or used["rect"] != rect:
            raise SystemExit(f"unexpected settings: {used}")

        file = out_dir / "predictions.json"
        dets = json.loads(file.read_text())
        ev = COCOeval(coco, coco.loadRes(dets), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        stats = {"ultralytics-val": {k: Validator.final[f"metrics/{v}(B)"] for k, v in NAMES.items()},
                 "coco-eval": dict(zip(NAMES, (ev.stats[0], ev.stats[1], ev.stats[3], ev.stats[4], ev.stats[5])))}
        for path, values in stats.items():
            run_id = make_run_id("D5a", "yolo26m", "fp32", f"torch-{name}_{path}")
            if path == "coco-eval":
                det = COCO_DIR.parent / "detections" / f"{run_id}.json"
                det.parent.mkdir(exist_ok=True)
                shutil.copyfile(file, det)
            diff = 100 * values["map50_95"] - PUBLISHED[head]
            row = base_row()
            row.update(
                run_id=run_id, experiment="D5a", model="yolo26m", precision="fp32", eval_batch=args.batch, dfine_commit=None,
                **{k: float(v) for k, v in values.items()},
                note=(
                    f"{'Ultralytics val, scored by faster-coco-eval' if path == 'ultralytics-val' else 'pycocotools on the predictions.json of the Ultralytics val run'}"
                    f", val2017 full, {len(dets)} detections. head {head}, {'published settings' if rect else 'square 640x640 input, not the published geometry'}, settings {used}, ultralytics {ultralytics.__version__}, "
                    f"weights yolo26m.pt sha256 {facts['weights_sha256']}. published mAP50-95 {PUBLISHED[head]} points, difference "
                    f"{diff:+.3f} points, within {LIMIT}: {abs(diff) <= LIMIT}. {torch_tf32_settings()}."),
            )
            append_result(row, RESULTS_DIR / "D5a.jsonl")
            print(run_id, {k: round(float(v), 5) for k, v in values.items()}, f"difference {diff:+.3f}", flush=True)


if __name__ == "__main__":
    main()
