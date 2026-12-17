# YOLO26m baseline

Written in D5a for Ultralytics 8.4.242 (tag
[`v8.4.242`](https://github.com/ultralytics/ultralytics/tree/v8.4.242)). Sources are marked as in `docs/trt_notes.md`:
**[doc]** official documentation, **[code]** source of the pinned version, **[inferred]** our conclusion.

**Status: our own accuracy numbers are not measured yet.** The run needs the GPU and is postponed until D2 is finished.

## Source

| Item | Value |
|---|---|
| Package | `ultralytics==8.4.242`, environment `.condaenv-yolo`, versions in `requirements-yolo.lock` |
| Weights | https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt |
| Weights SHA-256 | `401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7`, the digest shown by the GitHub release |
| Training data | **Objects365-v1 pre-training, then fine-tuning on COCO** ([paper](https://arxiv.org/abs/2606.03748), training details and section S3) |

`results/D5a_prep.json` holds the check of the downloaded file against this hash.

**Not the same training data as D-FINE-M.** The paper says that for the reported COCO detection benchmarks "all model sizes are
first pretrained on Objects365-v1 for 150 epochs, and are then fine-tuned on COCO", and that the released detection
checkpoints start from this pre-training. [doc] Our D-FINE-M checkpoint was trained on COCO only (`docs/baseline.md`). The
absolute mAP of the two models therefore also reflects this difference. The loss from FP32 to FP16 or INT8 within one model
is not affected by this difference in the base value. [inferred]

## Published accuracy

From the [README](https://github.com/ultralytics/ultralytics/blob/v8.4.242/README.md) and the
[model table](https://github.com/ultralytics/ultralytics/blob/v8.4.242/docs/macros/yolo-det-perf.md), for COCO val2017
at size 640: [doc]

| Path | mAP50-95 | Command given by Ultralytics |
|---|---:|---|
| One-to-many head with NMS | 53.1 | `yolo detect val data=coco.yaml device=0` |
| One-to-one head, NMS-free ("e2e" column) | 52.5 | the same with `nms=False` |

Both numbers come from the same weight file. The published speed of this model was measured with the NMS-free head
([model page](https://docs.ultralytics.com/models/yolo26)). [doc] So 53.1 and the published latency do not belong to the
same configuration. [inferred]

## Published evaluation settings

The command sets no other option, so these defaults apply: [code]

| Setting | Value | Where |
|---|---|---|
| `imgsz` | 640 | [`default.yaml`](https://github.com/ultralytics/ultralytics/blob/v8.4.242/ultralytics/cfg/default.yaml) |
| `rect` | **`True`** | [`model.py`](https://github.com/ultralytics/ultralytics/blob/v8.4.242/ultralytics/engine/model.py#L643), method default of `val()`, also used by the CLI. `default.yaml` says `False` |
| `conf` | 0.001 | [`validator.py`](https://github.com/ultralytics/ultralytics/blob/v8.4.242/ultralytics/engine/validator.py#L146) |
| `iou` (NMS) | 0.7 | [`validator.py`](https://github.com/ultralytics/ultralytics/blob/v8.4.242/ultralytics/engine/validator.py#L148) |
| `max_det` | 300 | [`detect/val.py`](https://github.com/ultralytics/ultralytics/blob/v8.4.242/ultralytics/models/yolo/detect/val.py#L71) |
| `batch` | 16 | `default.yaml` |
| Precision | FP32 | `quantize` is unset |
| Scoring | `faster-coco-eval` on `instances_val2017.json` | `coco_evaluate()` in `detect/val.py` |

### The input is not 640×640

With `rect=True`, images are sorted by aspect ratio and every batch gets its own shape, rounded up to a multiple of 32 plus
extra padding. A square image becomes 672×672 ([val docs](https://github.com/ultralytics/ultralytics/blob/v8.4.242/docs/en/modes/val.md#rectangular-validation-geometry-rect)). [doc]
`rect=False` pads every image to 640×640 and "matches the geometry of `predict()` and square fixed-shape exports". [doc]

A TensorRT engine with a fixed input therefore cannot be compared with 53.1 directly. Ultralytics' own test of TensorRT
11.5 reports mAP50-95 0.5267 for a YOLO26m FP16 engine with a static batch 1 input
([PR 27340](https://github.com/ultralytics/ultralytics/pull/27340)). [doc] The gap to 53.1 is larger than our 0.2 point
limit and may come mostly from this geometry. [inferred]

`scripts/d5a_eval.py` therefore runs both heads with `rect=True` (to check the published values) and with `rect=False`
(the PyTorch base for D5).

## Pre-processing

| Step | YOLO26m, `rect=False` [code] | D-FINE-M |
|---|---|---|
| Decode | OpenCV, BGR, then converted to RGB | PIL, RGB |
| Resize | Keeps the aspect ratio. The long side becomes 640, small images are enlarged. `cv2.INTER_LINEAR` | Stretches to 640×640, no padding |
| Padding | Centered, value 114, to 640×640 | None |
| Scaling | Divided by 255 | Divided by 255 |

Code: [`load_image`](https://github.com/ultralytics/ultralytics/blob/v8.4.242/ultralytics/data/base.py#L317) and
[`LetterBox`](https://github.com/ultralytics/ultralytics/blob/v8.4.242/ultralytics/data/augment.py#L1680).

The two models need different pre-processing, because each must get the input it was trained and published with. The rule in
`docs/protocol.md` stays valid: within one model, all precisions use the same code.

## Post-processing

The model has both heads, and the `nms` argument selects one
([guide](https://docs.ultralytics.com/guides/end2end-detection)). [doc]

| | One-to-many, `nms=None` (default) | One-to-one, `nms=False` |
|---|---|---|
| Raw output at 640×640 | `(N, 84, 8400)`: 4 box values, 80 class scores | `(N, max_det, 6)`: x1, y1, x2, y2, score, class |
| Box format | Center x, center y, width, height | Corners (xyxy) |
| Box unit | Pixels of the padded input | Pixels of the padded input |
| Scores | After sigmoid | After sigmoid |
| Selection inside the model | None | The `max_det` anchors with the best class score, then the best `max_det` anchor and class pairs. No IoU step |
| Selection outside | Score > 0.001, one box may keep several classes, NMS per class at IoU 0.7, best 300 | Score > 0.001 |

Code: [`head.py`](https://github.com/ultralytics/ultralytics/blob/v8.4.242/ultralytics/nn/modules/head.py#L38),
[`nms.py`](https://github.com/ultralytics/ultralytics/blob/v8.4.242/ultralytics/utils/nms.py#L16). [code]

- **`max_det` differs between val and export:** val uses 300, export and predict use 1000. In the NMS-free export the limit
  is part of the graph, so D5 must pass `max_det=300`. [code]
- **Back to image pixels:** subtract the padding, divide by the resize ratio of each axis, clip to the image. [code]
- **Class IDs:** the model gives 0 to 79. Ultralytics' `coco80_to_coco91_class()` is the same list as `COCO_IDS` in
  `scripts/pipeline.py` (check: `results/D5a_prep.json`). [code]
- **JSON:** boxes as x, y, width, height, rounded to 3 decimals, scores to 5. [code]

## The same scale as D-FINE

D-FINE's output is `pred_logits` and `pred_boxes`. Its post-processing applies the sigmoid, takes the best 300 query and
class pairs, and uses no score threshold and no NMS. The NMS-free head of YOLO26 is the same kind of selection, so it is
the closer counterpart. [inferred]

| Point | Effect on the comparison |
|---|---|
| Scoring | Same for both: `pycocotools`, the same annotation file, all 5000 images, at most 300 detections per image |
| Score threshold 0.001 for YOLO26, none for D-FINE | Removes only detections with very low scores. Keeping the published setting makes the check against 53.1 and 52.5 possible. The effect is expected to be small, not measured |
| NMS | If the one-to-many head is used, NMS is part of the model's result and its time belongs to end-to-end latency |

### Proposal for the shared evaluation script

`eval_coco.py` is written for D-FINE in three places: `preprocess(img)` returns only a tensor, `postprocess()` expects
logits and normalized boxes, and `TrtBackend` looks for the outputs `pred_logits` and `pred_boxes`. Proposed change, for a
decision in D5. No shared file was changed in D5a.

1. New file `scripts/yolo_pipeline.py` with `preprocess(img) -> (tensor, meta)` and
   `postprocess(raw, meta) -> labels, xyxy boxes, scores`. `meta` holds the image size, ratio and padding. These functions
   are our own code and follow the steps above.
2. In `pipeline.py`, a small table maps `--model` to its functions, its output names and its PyTorch loader. For D-FINE it
   holds the current functions, so the D-FINE path does not change. `TrtBackend` gets the output names as an argument.
3. `eval_coco.py` and `latency.py` call the functions from this table. Everything after "labels, boxes, scores" stays shared.
4. Checks before use:
   - D-FINE's FP32 mAP is identical before and after the change.
   - `yolo_pipeline.py` gives the same detections as Ultralytics' val with `rect=False`, as `check_prepost.py` did for
     D-FINE.

PyTorch runs of YOLO26 need `.condaenv-yolo`. Engines can be evaluated in the main environment, because
`yolo_pipeline.py` would not import Ultralytics.
