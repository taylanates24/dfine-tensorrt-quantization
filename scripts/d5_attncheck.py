"""D5: does a TensorRT engine compute what its ONNX model says? Build 1 against ONNX Runtime on 100 fixed val2017 images.

NV (reports/NV_mha_repro_2026-12-17.md) found that TensorRT 11.5 can fuse an attention whose operand comes through a
Transpose into one kernel that silently gives a wrong result, also in FP16. D-FINE was not affected; YOLO26m has attention
blocks (model.10 and model.22). Taylan's decision of 2026-12-17: every D5 engine, both sizes, is checked on build 1 before
its evaluation, in the form of D2's detection table (scripts/d2_batch.py check), and the run stops if the difference is large.

  python scripts/d5_attncheck.py --config <config> --size <640|1920>   (.condaenv-yolo, under scripts/gpu_run.sh)

Sides, each on the same 100 images (selection.pick("val2017", 100, 0)), with the shared YOLO26m pre- and post-processing
at the engine's size (d5_yolo.use_size, as latency at 1088x1920):
  reference  ONNX Runtime, CPU provider, graph optimizations off, on the ONNX model the engine was built from
  build 1    the TensorRT engine the D5 evaluation uses
  build 2    the configuration's second build: how far two TensorRT builds of the same model are apart, as D2's
             comparison column. Derived configurations get a second build for this check only; their mAP stays build 1's
Rule, D2's: a reference detection with score >= 0.5 is found when the other side has a detection of the same class with
IoU >= 0.9 and a score within 0.05. Extra: a detection of the other side with score >= 0.5 that the same rule does not find
in the reference. Non-finite values in the raw outputs are counted.
Unmatched share of a comparison: the larger of the not-found share and the extra share.
Stop rule (Taylan, 2026-12-17, replacing the first 5% rule, which INT8 exceeds between two builds alone, 7% in D2):
  detections  the unmatched share of build 1 against ONNX Runtime is above 2 x that of build 2 against build 1
              and above 15%, both together
  map         python scripts/d5_attncheck.py map --config <c>: |mAP(TensorRT build 1) - mAP(ONNX Runtime)| above 0.5 points,
              for configurations that have both mAPs (640x640; ONNX Runtime mAP: the derived configurations, d5_run.py ort)
Otherwise the values are written and the plan goes on. On a stop the row is written, then the script exits with status 3
and the plan stops.

The layer dump of build 1 (results/layers/<engine name>.json) gives the fused attention kernels: every layer whose name or
tactic contains "mha", with the ONNX nodes it covers. Rows go to results/D5_attncheck.jsonl.
"""

import argparse
import json
import sys

import numpy as np
import torch

from common import COCO_DIR, RESULTS_DIR, base_row, now
from d5_run import CONFIGS, engine
from d5_yolo import onnx_path, tag, use_size
from selection import pick

RULE = "detection with score >= 0.5 found again: same class, IoU >= 0.9, score within 0.05"
FACTOR, LIMIT, MAP_LIMIT = 2.0, 0.15, 0.005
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


def compare(ref, other):
    found = total = extra = own = 0
    for a, b in zip(ref, other):
        h = hits(a, b)
        found, total = found + int(h.sum()), total + len(h)
        e = hits(b, a)
        extra, own = extra + int((~e).sum()), own + len(e)
    nf, ex = (total - found) / total if total else 0.0, extra / own if own else 0.0
    return {"reference_detections": total, "found": found, "detections": own, "extra": extra,
            "not_found_share": nf, "extra_share": ex, "unmatched_share": max(nf, ex)}


def mha_layers(engine_path):
    path = RESULTS_DIR / "layers" / f"{engine_path.stem}.json"
    layers = json.loads(path.read_text())["Layers"]
    out = []
    for x in layers:
        if "mha" in x.get("Name", "").lower() or "mha" in x.get("TacticName", "").lower():
            onnx = [m.removeprefix("[ONNX Layer: ").removesuffix("]") for m in x.get("Metadata", "").split("\x1f") if m]
            out.append({"name": x["Name"], "layer_type": x.get("LayerType"), "tactic": x.get("TacticName"), "onnx_nodes": onnx})
    return str(path.relative_to(RESULTS_DIR.parent)), out


def map_gate(config):
    """|mAP(TensorRT build 1) - mAP(ONNX Runtime)| at 640x640, if both exist."""
    c = CONFIGS[config]
    var = f"tf32-{c['tf32']}-640x640-{config}-b1_trt-eval_"
    rows = lambda f: [json.loads(x) for x in (RESULTS_DIR / f).read_text().splitlines()] if (RESULTS_DIR / f).exists() else []
    trt = [r for r in rows("D5.jsonl") if var in r["run_id"] and r.get("status") != "invalid"]
    ort = [r for r in rows("D5_ort.jsonl") if f"_{config}_onnxruntime-eval_" in r["run_id"] and r.get("status") != "invalid"]
    row = {"date": now().isoformat(timespec="seconds"), "kind": "map", "config": config, "size": "640x640", "status": "valid",
           "trt_run_id": trt[-1]["run_id"] if trt else None, "ort_run_id": ort[-1]["run_id"] if ort else None,
           "stop_rule": f"|mAP TensorRT - mAP ONNX Runtime| above {MAP_LIMIT}"}
    if trt and ort:
        d = trt[-1]["map50_95"] - ort[-1]["map50_95"]
        row |= {"map_trt": trt[-1]["map50_95"], "map_ort": ort[-1]["map50_95"], "map_diff": d, "stop": abs(d) > MAP_LIMIT}
    else:
        row |= {"map_diff": None, "stop": False, "note": "no pair of TensorRT and ONNX Runtime mAP for this configuration"}
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row, indent=1))
    if row["stop"]:
        print(f"STOP: mAP of {config} differs from ONNX Runtime by more than {MAP_LIMIT * 100:.1f} points", file=sys.stderr)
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

    import onnxruntime

    import pipeline
    from yolo_pipeline import OUTPUTS, require_yolo_env

    require_yolo_env()
    if args.size != "640":
        use_size(args.size)
    load, prepare, decode = pipeline.model_functions(pipeline.model_spec("yolo26m"), None)
    model = onnx_path(args.size, c["onnx"])
    e1 = engine(args, 1)
    e2 = engine(args, 2)

    so = onnxruntime.SessionOptions()
    so.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    ort = onnxruntime.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
    inp = ort.get_inputs()[0]
    ort_dtype = np.float16 if inp.type == "tensor(float16)" else np.float32
    trt = {"build1": pipeline.TrtBackend(e1, outputs=OUTPUTS)}
    trt["build2"] = pipeline.TrtBackend(e2, outputs=OUTPUTS)

    names = pick("val2017", args.images, 0)
    dets = {k: [] for k in ("reference", *trt)}
    bad = dict.fromkeys(dets, 0)
    with torch.inference_mode():
        for name in names:
            x, meta = prepare(load(COCO_DIR / "val2017" / name))
            raw = {"reference": torch.from_numpy(ort.run(None, {inp.name: x[None].numpy().astype(ort_dtype)})[0]).float()}
            for k, b in trt.items():
                y = b(x[None].cuda())[0]
                torch.cuda.synchronize()
                raw[k] = y.float().cpu()
            for k, y in raw.items():
                bad[k] += int((~torch.isfinite(y)).sum())
                labels, boxes, scores = decode((y,), meta[None])
                dets[k].append((labels[0], boxes[0], scores[0]))

    kernels_path, kernels = mha_layers(e1)
    res = {"build1_against_reference": compare(dets["reference"], dets["build1"]),
           "build2_against_build1": compare(dets["build1"], dets["build2"])}
    u, u2 = res["build1_against_reference"]["unmatched_share"], res["build2_against_build1"]["unmatched_share"]
    stop = u > FACTOR * u2 and u > LIMIT
    env = base_row()
    row = {"date": now().isoformat(timespec="seconds"), "config": args.config, "size": tag(args.size), "images": args.images,
           "seed": 0, "status": "valid", "onnx": str(model.relative_to(RESULTS_DIR.parent)),
           "engine_build1": str(e1.relative_to(RESULTS_DIR.parent)), "engine_build2": str(e2.relative_to(RESULTS_DIR.parent)),
           "reference": f"onnxruntime {onnxruntime.__version__}, CPUExecutionProvider, graph optimizations off, input {inp.type}",
           "tensorrt": env.get("tensorrt"), "rule": RULE, "kind": "detections",
           "stop_rule": f"unmatched share against ONNX Runtime above {FACTOR:g} x the build 2 against build 1 share and above {LIMIT}",
           **res, "non_finite": bad, "stop": stop, "layer_dump": kernels_path, "mha_layers": kernels}
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: v for k, v in row.items() if k != "mha_layers"}, indent=1))
    print(f"{len(kernels)} fused attention layers:", sorted({k['tactic'] or k['name'] for k in kernels}))
    if stop:
        print(f"STOP: {args.config} at {tag(args.size)}: unmatched share {u:.3f} against ONNX Runtime, build 2 against build 1 {u2:.3f}",
              file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
