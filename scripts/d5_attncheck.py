# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5: does a TensorRT engine compute what its ONNX model says? Build 1 against ONNX Runtime on 100 fixed val2017 images.

NV (reports/NV_mha_repro_2026-12-17.md) found that TensorRT 11.5 can fuse an attention whose operand comes through a
Transpose into one kernel that silently gives a wrong result, also in FP16. D-FINE was not affected; YOLO26m has attention
blocks (model.10 and model.22). Taylan's decision of 2026-12-17: every D5 engine, both sizes, is checked on build 1 before
its evaluation, in the form of D2's detection table (scripts/d2_batch.py check). Since Taylan's second decision of
2026-12-17 the table is only reported; the stops are the mAP rules below.

  python scripts/d5_attncheck.py --config <config> --size <640|1920>   (.condaenv-yolo, under scripts/gpu_run.sh)

Sides, each on the same 100 images (selection.pick("val2017", 100, 0)), with the shared YOLO26m pre- and post-processing
at the engine's size (d5_yolo.use_size, as latency at 1088x1920):
  reference  ONNX Runtime, CUDA provider (scripts/d5_ortcuda.py, d2_diag.py's settings), graph optimizations off, on the
             ONNX model the engine was built from. The first row of int8-entropy-attnfp16 (22:45) used the CPU provider
  build 1    the TensorRT engine the D5 evaluation uses
  build 2    the configuration's second build: how far two TensorRT builds of the same model are apart, as D2's
             comparison column. Derived configurations get a second build for this check only; their mAP stays build 1's
Rule, D2's: a reference detection with score >= 0.5 is found when the other side has a detection of the same class with
IoU >= 0.9 and a score within 0.05. Extra: a detection of the other side with score >= 0.5 that the same rule does not find
in the reference. Non-finite values in the raw outputs are counted.
Unmatched share of a comparison: the larger of the not-found share and the extra share.
Reasons of the unmatched detections, each counted once, in this order, against all detections of the other side:
  score  a detection of the same class with IoU >= 0.9 exists, its score differs by more than 0.05
         (score_below_0.5: of these, those whose best such detection has a score below 0.5)
  class  none of the above, but a detection of another class with IoU >= 0.9 and a score within 0.05
  box    none of the above, a detection of the same class with 0.5 <= IoU < 0.9
  none   no detection of the same class with IoU >= 0.5
Stop rules (Taylan, 2026-12-17, second decision: the detection table no longer stops; a real kernel fault spoils nearly
every detection, as D-FINE's mAP of 0.02 did):
  python scripts/d5_attncheck.py map --config <c>, for the INT8 configurations at 640x640, after their mAPs:
  - |mAP(TensorRT build 1) - mAP(ONNX Runtime)| above 0.5 points (ONNX Runtime mAP: d5_run.py ort), or
  - mAP(TensorRT build 1) more than 3 points below the TensorRT FP16 mAP at 640x640 (configuration fp16, build 1).
On a stop the row is written, then the script exits with status 3 and the plan stops. A missing mAP is an error (exit 1).

The layer dump of build 1 (results/layers/<engine name>.json) gives the fused attention kernels: every layer whose name or
tactic contains "mha", with the ONNX nodes it covers. Rows go to results/D5_attncheck.jsonl.
"""

import argparse
import json
import sys

import torch

from common import COCO_DIR, RESULTS_DIR, base_row, now
from d5_ortcuda import OrtCuda
from d5_run import CONFIGS, engine
from d5_yolo import onnx_path, tag, use_size
from selection import pick

RULE = "detection with score >= 0.5 found again: same class, IoU >= 0.9, score within 0.05"
MAP_LIMIT, FP16_LIMIT = 0.005, 0.03
OUT = RESULTS_DIR / "D5_attncheck.jsonl"


def iou(a, b):
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).clamp(min=0).prod(-1)
    return inter / (area(a)[:, None] + area(b)[None] - inter)


def hits(ref, other):
    """For each detection of ref with score >= 0.5: is there one in other that the rule accepts?"""
    (c1, x1, s1), (c2, x2, s2) = ref, other
    keep = s1 >= 0.5
    if not keep.any():
        return torch.zeros(0, dtype=torch.bool)
    return ((iou(x1[keep].double(), x2.double()) >= 0.9) & (c1[keep][:, None] == c2[None])
            & ((s1[keep][:, None] - s2[None]).abs() <= 0.05)).any(1)


REASONS = ("score", "score_below_0.5", "class", "box", "none")


def reasons(ref, other, missed):
    """Why the detections of ref (score >= 0.5) marked in missed were not found in other: see the module docstring."""
    (c1, x1, s1), (c2, x2, s2) = ref, other
    keep = s1 >= 0.5
    c1, x1, s1 = c1[keep][missed], x1[keep][missed], s1[keep][missed]
    out = dict.fromkeys(REASONS, 0)
    if not len(c1):
        return out
    o = iou(x1.double(), x2.double())
    same = c1[:, None] == c2[None]
    close = (s1[:, None] - s2[None]).abs() <= 0.05
    for i in range(len(c1)):
        tight = (o[i] >= 0.9) & same[i]
        if tight.any():
            out["score"] += 1
            best = torch.where(tight, o[i], torch.full_like(o[i], -1)).argmax()
            out["score_below_0.5"] += int(s2[best] < 0.5)
        elif ((o[i] >= 0.9) & ~same[i] & close[i]).any():
            out["class"] += 1
        elif ((o[i] >= 0.5) & same[i]).any():
            out["box"] += 1
        else:
            out["none"] += 1
    return out


def compare(ref, other):
    found = total = extra = own = 0
    why_nf, why_ex = dict.fromkeys(REASONS, 0), dict.fromkeys(REASONS, 0)
    for a, b in zip(ref, other):
        h = hits(a, b)
        found, total = found + int(h.sum()), total + len(h)
        e = hits(b, a)
        extra, own = extra + int((~e).sum()), own + len(e)
        for k, v in reasons(a, b, ~h).items():
            why_nf[k] += v
        for k, v in reasons(b, a, ~e).items():
            why_ex[k] += v
    nf, ex = (total - found) / total if total else 0.0, extra / own if own else 0.0
    return {"reference_detections": total, "found": found, "detections": own, "extra": extra,
            "not_found_share": nf, "extra_share": ex, "unmatched_share": max(nf, ex),
            "not_found_reasons": why_nf, "extra_reasons": why_ex}


def mha_layers(engine_path):
    path = RESULTS_DIR / "layers" / f"{engine_path.stem}.json"
    layers = json.loads(path.read_text())["Layers"]
    out = []
    for x in layers:
        if "mha" in x.get("Name", "").lower() or "mha" in x.get("TacticName", "").lower():
            onnx = [m.removeprefix("[ONNX Layer: ").removesuffix("]") for m in x.get("Metadata", "").split("\x1f") if m]
            out.append({"name": x["Name"], "layer_type": x.get("LayerType"), "tactic": x.get("TacticName"), "onnx_nodes": onnx})
    return str(path.relative_to(RESULTS_DIR.parent)), out


def trt_eval(config):
    c = CONFIGS[config]
    var = f"tf32-{c['tf32']}-640x640-{config}-b1_trt-eval_"
    return [r for r in rows("D5.jsonl") if var in r["run_id"] and r.get("status") != "invalid"]


def rows(name):
    return [json.loads(x) for x in (RESULTS_DIR / name).read_text().splitlines()] if (RESULTS_DIR / name).exists() else []


def map_gate(config):
    """The two mAP stop rules at 640x640 (module docstring)."""
    if CONFIGS[config]["precision"] != "int8":
        raise SystemExit("the mAP rules are for the INT8 configurations")
    trt, fp16 = trt_eval(config), trt_eval("fp16")
    ort = [r for r in rows("D5_ort.jsonl") if f"_{config}_onnxruntime-eval_" in r["run_id"] and r.get("status") != "invalid"]
    missing = [k for k, v in (("TensorRT", trt), ("ONNX Runtime", ort), ("TensorRT FP16", fp16)) if not v]
    if missing:
        raise SystemExit(f"{config}: no valid mAP row for {', '.join(missing)}")
    t, o, h = trt[-1], ort[-1], fp16[-1]
    d, drop = t["map50_95"] - o["map50_95"], h["map50_95"] - t["map50_95"]
    stop_ort, stop_fp16 = abs(d) > MAP_LIMIT, drop > FP16_LIMIT
    row = {"date": now().isoformat(timespec="seconds"), "kind": "map", "config": config, "size": "640x640", "status": "valid",
           "trt_run_id": t["run_id"], "ort_run_id": o["run_id"], "fp16_run_id": h["run_id"],
           "map_trt": t["map50_95"], "map_ort": o["map50_95"], "map_fp16": h["map50_95"],
           "map_diff": d, "map_drop_from_fp16": drop, "stop_ort": stop_ort, "stop_fp16": stop_fp16, "stop": stop_ort or stop_fp16,
           "stop_rule": f"|mAP TensorRT - mAP ONNX Runtime| above {MAP_LIMIT}, or mAP TensorRT below mAP TensorRT FP16 by more than {FP16_LIMIT}"}
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row, indent=1))
    if row["stop"]:
        print(f"STOP: {config}: mAP {t['map50_95']:.4f}, ONNX Runtime {o['map50_95']:.4f}, FP16 {h['map50_95']:.4f}", file=sys.stderr)
        sys.exit(3)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "map":
        p = argparse.ArgumentParser()
        p.add_argument("map")
        p.add_argument("--config", choices=list(CONFIGS), required=True)
        return map_gate(p.parse_args().config)
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=list(CONFIGS), required=True)
    p.add_argument("--size", choices=["640", "1920"], required=True)
    p.add_argument("--images", type=int, default=100)
    args = p.parse_args()
    c = CONFIGS[args.config]
    if c.get("derived") and args.size != "640":
        raise SystemExit(f"{args.config} is a 640x640 model")

    import pipeline
    from yolo_pipeline import OUTPUTS, require_yolo_env

    require_yolo_env()
    if args.size != "640":
        use_size(args.size)
    load, prepare, decode = pipeline.model_functions(pipeline.model_spec("yolo26m"), None)
    model = onnx_path(args.size, c["onnx"])
    e1 = engine(args, 1)
    e2 = engine(args, 2)

    ort = OrtCuda(model)
    trt = {"build1": pipeline.TrtBackend(e1, outputs=OUTPUTS)}
    trt["build2"] = pipeline.TrtBackend(e2, outputs=OUTPUTS)

    names = pick("val2017", args.images, 0)
    dets = {k: [] for k in ("reference", *trt)}
    bad = dict.fromkeys(dets, 0)
    with torch.inference_mode():
        for name in names:
            x, meta = prepare(load(COCO_DIR / "val2017" / name))
            raw = {"reference": torch.from_numpy(ort(x[None].numpy())[0]).float()}
            for k, b in trt.items():
                y = b(x[None].cuda())[0]
                torch.cuda.synchronize()
                raw[k] = y.float().cpu()
            for k, y in raw.items():
                bad[k] += int((~torch.isfinite(y)).sum())
                labels, boxes, scores = decode((y,), meta[None])
                dets[k].append((labels[0], boxes[0], scores[0]))

    ort.close()
    kernels_path, kernels = mha_layers(e1)
    res = {"build1_against_reference": compare(dets["reference"], dets["build1"]),
           "build2_against_build1": compare(dets["build1"], dets["build2"])}
    env = base_row()
    row = {"date": now().isoformat(timespec="seconds"), "config": args.config, "size": tag(args.size), "images": args.images,
           "seed": 0, "status": "valid", "onnx": str(model.relative_to(RESULTS_DIR.parent)),
           "engine_build1": str(e1.relative_to(RESULTS_DIR.parent)), "engine_build2": str(e2.relative_to(RESULTS_DIR.parent)),
           "reference": ort.describe(), "reference_providers": ort.info,
           "tensorrt": env.get("tensorrt"), "rule": RULE, "kind": "detections",
           "stop_rule": "none: reported only (the stops are the mAP rules of the map step)",
           **res, "non_finite": bad, "stop": False, "layer_dump": kernels_path, "mha_layers": kernels}
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: v for k, v in row.items() if k != "mha_layers"}, indent=1))
    print(f"{len(kernels)} fused attention layers:", sorted({k['tactic'] or k['name'] for k in kernels}))


if __name__ == "__main__":
    main()
