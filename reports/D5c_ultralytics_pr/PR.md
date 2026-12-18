# Keep the TopK score selection of end-to-end heads out of INT8 in TensorRT exports

## Summary

`format=engine, int8=True, nms=False` exports of YOLO26 put INT8 Q/DQ on the class scores inside the end-to-end head:
ModelOpt quantizes the inputs of the head's `TopK` and `Flatten` nodes (7 Q/DQ pairs in YOLO26m exported from
main: `Reshape_6_output_0`, `TopK_output_0`, `Flatten_output_0`, `GatherElements_1_output_0`, `Reshape_7_output_0`, `TopK_2_output_0`, `Flatten_3_output_0`). Every score the engine returns is then capped at the largest
value the calibrated INT8 range holds. This PR adds those nodes to
`head_output_pattern()` when the graph has a `TopK`, so only end-to-end graphs change.

This is a second gap of the same kind as #27751 / #27775 (the one-to-one class branch), in the same head and the same
INT8 path: #27775 keeps `one2one_cv3` in float, but the score selection after the sigmoid is not under `one2one_cv3`.

## Cause

`modelopt_quantize_onnx()` passes no `op_types_to_quantize`, so ModelOpt quantizes the op types of ONNX Runtime's QDQ
registry, which include `TopK`, `Flatten` and `GatherElements`, so the score tensors that feed the top-k selection get
Q/DQ pairs, all of them carrying sigmoid scores. With entropy calibration the
limit comes from a single image: ONNX Runtime builds its histogram with 128 bins over the range of the first calibration
image, and the smallest threshold it tries is 65/64 of that image's highest value. Most of the 80 x anchors scores are
close to zero, so this smallest threshold wins:

| Export, calibration | Highest score in the first image | Highest score the INT8 model can return |
|---|---|---|
| this repository's `main`, 640x640, 500 images | 0.964 | 0.979 |
| 8.4.242 settings, my own image order, 640x640, 500 images | 0.960 | 0.975 |
| this repository's `main`, 1088x1920, 16 images | 0.917 | 0.932 |
| 8.4.242 settings, my own image order, 1088x1920, 500 images | 0.328 | 0.333 |

So an export whose first calibration image happens to hold no confident detection caps the scores of every later image.
In the last row no detection can pass a 0.5 threshold.

## Change

```diff
 
 
 def head_output_pattern(graph) -> re.Pattern:
-    """Return a pattern for the head's output layers in an ONNX graph: its bare convolutions and DFL."""
+    """Return a pattern for the head's output layers in an ONNX graph: bare convolutions, DFL and end-to-end TopK."""
     # search, not match: nms=True exports prefix every name with "/model"; torch<1.13 and YOLO-NAS graphs have none
     head = max((int(m[1]) for n in graph.node if (m := re.search(r"/model\.(\d+)/", n.name))), default=-1)
-    return re.compile(rf".*/model\.{head}/((?!.*/conv/).*/Conv(Transpose)?$|dfl/)")
+    # End-to-end heads pick their detections with TopK: INT8 Q/DQ on its inputs caps every score at the calibrated range
+    topk = r"|(TopK|Flatten)(_\d+)?$" if any(n.op_type == "TopK" for n in graph.node) else ""
+    return re.compile(rf".*/model\.{head}/((?!.*/conv/).*/Conv(Transpose)?$|dfl/{topk})")
 
 
 def modelopt_quantize_onnx(
```

`nms=None` (the default) and `nms=True` graphs have no `TopK` in the head, so their pattern is unchanged. The ONNX
Runtime INT8 path (`utils/export/onnx.py`) already excludes every non-weighted op, so it does not change either.

## Results

YOLO26m, main at `144501dd7`, RTX 4080, TensorRT 11.5.0.63, ModelOpt 0.49.0, `format=engine, int8=True, nms=False,
batch=1`, the same 500 calibration images for both runs (COCO train2017, fixed list).

| | without this PR | with this PR |
|---|---|---|
| Q/DQ on the score selection, 640 | Reshape_6_output_0, TopK_output_0, Flatten_output_0, GatherElements_1_output_0, Reshape_7_output_0, TopK_2_output_0, Flatten_3_output_0 | none |
| mAP50-95, `model.val()` on COCO val2017, 640 | 0.5162 | 0.5187 |
| mAP50-95, pycocotools on COCO val2017, 640 | 0.5163 | 0.5189 |
| Detections with score >= 0.5 on 100 val2017 images, 1088x1920 (16 calibration images) | 510 (highest score 0.932) | 519 (highest score 0.957) |

For reference, the FP16 engine of the same model scores 0.5248 mAP50-95 at 640 in the same
pycocotools evaluation.

## Other heads

I checked where ModelOpt puts Q/DQ for YOLO26n detect, seg, pose, obb and cls graphs built from the yaml files (random
weights, so placement only, no accuracy), with and without the change:

| Graph | Q/DQ pairs removed by this PR |
|---|---|
| yolo26n (nms=None) | none (pattern unchanged) |
| yolo26n-seg (nms=None) | none (pattern unchanged) |
| yolo26n-pose (nms=None) | none (pattern unchanged) |
| yolo26n-obb (nms=None) | none (pattern unchanged) |
| yolo26n-cls (nms=None) | none (pattern unchanged) |
| yolo26n (nms=False) | Flatten_output_0, GatherElements_output_0, ReduceMax_output_0 |
| yolo26n-seg (nms=False) | Flatten_output_0, GatherElements_output_0, ReduceMax_output_0 |
| yolo26n-pose (nms=False) | Flatten_output_0, GatherElements_output_0, ReduceMax_output_0 |
| yolo26n-obb (nms=False) | Flatten_output_0, GatherElements_output_0, ReduceMax_output_0 |
| yolo26n-cls (nms=False) | none (pattern unchanged) |

Not tested: accuracy of the seg, pose and obb heads, other model families (YOLO11, YOLOE, RT-DETR), and `nms=True` exports.
