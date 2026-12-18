# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5c: write reports/D5c_ultralytics_pr/PR.md, the draft of an Ultralytics pull request, from results/ only.

  python scripts/d5c_pr.py

Nothing is sent anywhere. The numbers come from results/D5c_ultra.jsonl (Ultralytics' export and val on main, without and
with reports/D5c_ultralytics_pr/head_pattern.patch), results/D5cU.jsonl (the same engines in this repo's COCO evaluation),
results/D5c_heads.json (which Q/DQ ModelOpt drops in every YOLO26 head) and results/D5.jsonl (FP16 for reference).
"""

import json
from pathlib import Path

from common import RESULTS_DIR
from d5_report import jsonl

OUT = RESULTS_DIR.parent / "reports" / "D5c_ultralytics_pr" / "PR.md"


def last(kind, tree, size):
    rows = [r for r in jsonl("D5c_ultra.jsonl") if r["kind"] == kind and r["tree"] == tree and r["size"] == size]
    return rows[-1] if rows else None


def ours(tree):
    rows = [r for r in jsonl("D5cU.jsonl") if f"ultra-{tree}-640_trt-eval" in r["run_id"] and r.get("status") == "valid"]
    return rows[-1] if rows else None


def fp16():
    rows = [r for r in jsonl("D5.jsonl") if "-640x640-fp16-b1_trt-eval_" in r["run_id"] and r.get("status") == "valid"]
    return rows[-1] if rows else None


def n(x, d=3):
    return "not measured" if x is None else f"{x:.{d}f}"


def main():
    v = {t: last("ultralytics-val", t, "640") for t in ("main", "patched")}
    q = {(t, s): last("qdq", t, s) for t in ("main", "patched") for s in ("640", "1920")}
    c = {t: last("count1920", t, "1920") for t in ("main", "patched")}
    e = {t: last("export", t, "1920") for t in ("main", "patched")}
    o = {t: ours(t) for t in ("main", "patched")}
    commit = (last("export", "main", "640") or {}).get("ultralytics", {}).get("commit", "?")
    h = fp16()
    main_q = [f for f in (q[("main", "640")] or {"onnx_files": {}})["onnx_files"].values() if f["qdq_pairs"]]
    main_q = main_q[0]["score_path_qdq"] if main_q else []
    first = json.loads((RESULTS_DIR / "D5c_firstimage.json").read_text())["rows"]
    label = {"Ultralytics main": "this repository's `main`", "D5": "8.4.242 settings, my own image order"}
    first_lines = [f"| {label[r['source']]}, {r['size']}, {r['images']} images | {r['first_image_highest_score']:.3f} | {r['score_cap']:.3f} |"
                   for r in sorted(first, key=lambda r: -r["score_cap"])]
    main_q = [f for f in (q[("main", "640")] or {"onnx_files": {}})["onnx_files"].values() if f["qdq_pairs"]]
    main_q = main_q[0]["score_path_qdq"] if main_q else []
    caps = {m["size"]: m["score_cap"] for m in json.loads((RESULTS_DIR / "D5_head_scales.json").read_text())["models"]
            if m["config"] == "int8-ultralytics"}

    def score_qdq(t, s):
        r = q[(t, s)]
        if not r:
            return "not measured"
        x = [f for f in r["onnx_files"].values() if f["qdq_pairs"]]
        return ", ".join(t.split("/")[-1] for t in x[0]["score_path_qdq"]) if x and x[0]["score_path_qdq"] else "none"

    heads = json.loads((RESULTS_DIR / "D5c_heads.json").read_text())["models"]
    head_lines = []
    for r in heads:
        removed = sorted(t.split("/")[-1] for t in r.get("main+narrow_qdq_removed", {})) if r["end_to_end"] else []
        head_lines.append(f"| {r['model'].split('/')[-1].replace('.onnx', '')} ({'nms=False' if r['model'].startswith('heads_e2e/') else 'nms=None'}) | "
                          f"{', '.join(removed) if removed else 'none (pattern unchanged)'} |")
    count = lambda t: "not measured" if not c[t] else f"{c[t]['detections_score_ge_0_5']} (highest score {c[t]['max_score']:.3f})"
    imgs = lambda t: f"{round(500 * e[t]['fraction'])}" if e[t] and e[t].get("fraction") else "500"
    body = f"""# Keep the TopK score selection of end-to-end heads out of INT8 in TensorRT exports

## Summary

`format=engine, int8=True, nms=False` exports of YOLO26 put INT8 Q/DQ on the class scores inside the end-to-end head:
ModelOpt quantizes the inputs of the head's `TopK` and `Flatten` nodes ({len(main_q)} Q/DQ pairs in YOLO26m exported from
main: {", ".join(f"`{t.split('/')[-1]}`" for t in main_q)}). Every score the engine returns is then capped at the largest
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
{chr(10).join(first_lines)}

So an export whose first calibration image happens to hold no confident detection caps the scores of every later image.
In the last row no detection can pass a 0.5 threshold.

## Change

```diff
{Path(RESULTS_DIR.parent / 'reports' / 'D5c_ultralytics_pr' / 'head_pattern.patch').read_text().split('@@', 2)[-1].split(chr(10), 1)[1].rstrip()}
```

`nms=None` (the default) and `nms=True` graphs have no `TopK` in the head, so their pattern is unchanged. The ONNX
Runtime INT8 path (`utils/export/onnx.py`) already excludes every non-weighted op, so it does not change either.

## Results

YOLO26m, main at `{commit[:9]}`, RTX 4080, TensorRT 11.5.0.63, ModelOpt 0.49.0, `format=engine, int8=True, nms=False,
batch=1`, the same 500 calibration images for both runs (COCO train2017, fixed list).

| | without this PR | with this PR |
|---|---|---|
| Q/DQ on the score selection, 640 | {score_qdq('main', '640')} | {score_qdq('patched', '640')} |
| mAP50-95, `model.val()` on COCO val2017, 640 | {n((v['main'] or {}).get('map50_95'), 4)} | {n((v['patched'] or {}).get('map50_95'), 4)} |
| mAP50-95, pycocotools on COCO val2017, 640 | {n((o['main'] or {}).get('map50_95'), 4)} | {n((o['patched'] or {}).get('map50_95'), 4)} |
| Detections with score >= 0.5 on 100 val2017 images, 1088x1920 ({imgs('main')} calibration images) | {count('main')} | {count('patched')} |

For reference, the FP16 engine of the same model scores {n((h or {}).get('map50_95'), 4)} mAP50-95 at 640 in the same
pycocotools evaluation.

## Other heads

I checked where ModelOpt puts Q/DQ for YOLO26n detect, seg, pose, obb and cls graphs built from the yaml files (random
weights, so placement only, no accuracy), with and without the change:

| Graph | Q/DQ pairs removed by this PR |
|---|---|
{chr(10).join(head_lines)}

Not tested: accuracy of the seg, pose and obb heads, other model families (YOLO11, YOLOE, RT-DETR), and `nms=True` exports.
"""
    OUT.write_text(body)
    print(OUT)


if __name__ == "__main__":
    main()
