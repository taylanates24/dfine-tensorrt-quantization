"""D2b: FP32, FP16 and the final INT8 configuration of D2 at 1920x1088 (width x height) instead of 640x640.

An extra reference only, the protocol stays at 640x640. 1088 and not 1080, because the sides must be multiples of 32.
The model was trained at 640x640 and COCO images are enlarged to 1920x1088, so its mAP here is not comparable with 640.

  export    ONNX export with eval_spatial_size [1088, 1920]. Checks that the position embedding and the decoder's
            anchors were made for this size and not loaded from the checkpoint, and that ONNX Runtime agrees with PyTorch
  fp16      FP16 model with the node list AutoCast kept in FP32 at 640 (results/autocast_D1.json)
  quantize  entropy calibration at 1920x1088 with ModelOpt, nodes left out as in the D2 variant --variant
  build, eval, latency, profile    the shared scripts with another pre-processing size
  ort-eval  full val2017 mAP of the Q/DQ model in ONNX Runtime

Pre-processing is the plain resize of pipeline.py with the other size. The shared scripts are not changed: this file
replaces their preprocess function while it runs. Rows go to results/D2b.jsonl, D2b_ort.jsonl and D2b_profile.jsonl.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import torchvision.transforms.v2.functional as F

from common import DFINE_DIR, RESULTS_DIR, ROOT, now

HEIGHT, WIDTH = 1088, 1920
OUT_DIR = ROOT / "engines" / "D2b"
MODELS = {"fp32": OUT_DIR / "dfine-m_1920x1088_fp32.onnx", "fp16": OUT_DIR / "dfine-m_1920x1088_fp16.onnx"}
VARIANTS = {  # patterns of D2's derived variants, as ModelOpt nodes_to_exclude
    "encoder-noattn": ["/model/backbone/", "/model/decoder/", r".*self_attn/MatMul_[34]$"],
    "encoder-decoder-noattn-nocoord": ["/model/backbone/", r".*self_attn/MatMul_[34]$",
                                       r"/model/decoder/decoder/(Add|Clip)(_\d+)?$", r".*cross_attn/(Add|Mul_\d+)$"],
}


def preprocess(img):
    """pipeline.preprocess with another size: plain resize, no padding, CHW float32 in [0, 1]."""
    img = F.resize(img.convert("RGB"), [HEIGHT, WIDTH])
    return F.pil_to_tensor(img).float() / 255.0


def load_model():
    """D-FINE-M for this input size, and the size-dependent tensors with a record of where they come from."""
    sys.path.insert(0, str(DFINE_DIR))
    from src.core import YAMLConfig

    cfg = YAMLConfig(str(DFINE_DIR / "configs/dfine/dfine_hgnetv2_m_coco.yml"), eval_spatial_size=[HEIGHT, WIDTH])
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    ckpt = torch.load("data/weights/dfine_m_coco.pth", map_location="cpu", weights_only=True)
    state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
    own = cfg.model.state_dict()
    other_size = [k for k, v in state.items() if k in own and own[k].shape != v.shape]
    if set(other_size) - {"decoder.anchors", "decoder.valid_mask"}:
        raise SystemExit(f"weights of another size: {other_size}")
    missing = cfg.model.load_state_dict({k: v for k, v in state.items() if k not in ("decoder.anchors", "decoder.valid_mask")}, strict=False)
    if set(missing.missing_keys) - {"decoder.anchors", "decoder.valid_mask"} or missing.unexpected_keys:
        raise SystemExit(f"checkpoint does not fit: {missing}")

    # Independent calculation of both tensors, straight from the definition
    shapes = [(HEIGHT // s, WIDTH // s) for s in (8, 16, 32)]
    anchors = []
    for lvl, (h, w) in enumerate(shapes):
        for y in range(h):
            row = torch.stack([(torch.arange(w) + 0.5) / w, torch.full((w,), (y + 0.5) / h),
                               torch.full((w,), 0.05 * 2**lvl), torch.full((w,), 0.05 * 2**lvl)], 1)
            anchors.append(row)
    anchors = torch.cat(anchors)
    ok = ((anchors > 0.01) & (anchors < 0.99)).all(1, keepdim=True)
    anchors = torch.where(ok, torch.log(anchors / (1 - anchors)), torch.inf)
    made = cfg.model.decoder.anchors[0]
    same = torch.isinf(anchors) == torch.isinf(made)
    close = float((anchors - made)[torch.isfinite(anchors)].abs().max())
    h, w = shapes[2]
    omega = 1.0 / 10000.0 ** (torch.arange(64) / 64)
    y, x = torch.arange(h).repeat_interleave(w)[:, None] * omega, torch.arange(w).repeat(h)[:, None] * omega
    pos, pos_made = torch.cat([y.sin(), y.cos(), x.sin(), x.cos()], 1), cfg.model.encoder.pos_embed2[0]
    info = {"eval_spatial_size": [HEIGHT, WIDTH], "feature_sizes_hxw": shapes, "anchors_in_checkpoint": list(state["decoder.anchors"].shape)
            if "decoder.anchors" in state else None, "anchors_made": list(made.shape), "anchors_expected": sum(a * b for a, b in shapes),
            "anchors_max_diff_from_own_calculation": close, "anchors_same_invalid_positions": bool(same.all()),
            "encoder_tokens": int(pos_made.shape[0]), "position_embedding_max_diff_from_own_calculation": float((pos - pos_made).abs().max())}
    if not same.all() or close > 1e-3 or info["position_embedding_max_diff_from_own_calculation"] > 1e-3 or made.shape[0] != info["anchors_expected"]:
        raise SystemExit(f"anchors or position embedding do not belong to this size: {info}")
    return cfg.model.deploy().eval(), info


def export(args):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from PIL import Image

    from common import COCO_DIR
    from d2_batch import node_types
    from export_onnx import RawOutputs
    from selection import pick

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    net, info = load_model()
    model = RawOutputs(net).eval()
    with torch.inference_mode():
        torch.onnx.export(model, (torch.rand(1, 3, HEIGHT, WIDTH),), str(MODELS["fp32"]), opset_version=19, dynamo=False,
                          do_constant_folding=True, input_names=["images"], output_names=["pred_logits", "pred_boxes"])
    m = onnx.load(str(MODELS["fp32"]))
    onnx.checker.check_model(m, full_check=True)
    one = onnx.load(str(ROOT / "engines/dfine-m_fp32.onnx"))
    names = lambda g: [(n.op_type, n.name) for n in g.graph.node]
    s = ort.InferenceSession(str(MODELS["fp32"]), providers=["CPUExecutionProvider"])
    diffs = []
    for name in pick("val2017", 4, 0):
        with Image.open(COCO_DIR / "val2017" / name) as img:
            x = preprocess(img)[None]
        with torch.inference_mode():
            a = model(x)
        b = s.run(None, {"images": x.contiguous().numpy()})
        conf = a[0].sigmoid().amax(-1)[0] >= 0.3
        diffs.append({"image": name, "confident": int(conf.sum()), "max_logit_diff": float(np.abs(a[0].numpy() - b[0])[0][conf.numpy()].max(initial=0)),
                      "max_box_diff": float(np.abs(a[1].numpy() - b[1])[0][conf.numpy()].max(initial=0))})
    info |= {"date": now().isoformat(timespec="seconds"), "file": str(MODELS["fp32"].relative_to(ROOT)),
             "sha256": hashlib.sha256(MODELS["fp32"].read_bytes()).hexdigest(), "nodes": len(m.graph.node),
             "same_node_names_as_640": names(m) == names(one), "onnx_against_pytorch_cpu": diffs}
    (RESULTS_DIR / "D2b_export.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))


def fp16(args):
    import re

    import onnx
    from d2_batch import differences
    from modelopt.onnx.autocast.convert import convert_to_f16

    d1 = json.loads((RESULTS_DIR / "autocast_D1.json").read_text())
    names = [n["node"] for n in d1["fp32_nodes"]]
    source = onnx.load(str(MODELS["fp32"]))
    have = {n.name for n in source.graph.node}
    absent = [n for n in names if n not in have]
    model = convert_to_f16(source, keep_io_types=True, nodes_to_exclude=[f"^{re.escape(n)}$" for n in names])
    onnx.save(model, str(MODELS["fp16"]))
    onnx.checker.check_model(str(MODELS["fp16"]))
    diff = differences(model, onnx.load(str(ROOT / d1["output"])), 1)
    info = {"date": now().isoformat(timespec="seconds"), "file": str(MODELS["fp16"].relative_to(ROOT)),
            "sha256": hashlib.sha256(MODELS["fp16"].read_bytes()).hexdigest(), "fp32_nodes_from": "results/autocast_D1.json",
            "fp32_nodes": len(names), "names_not_in_this_graph": absent, "precision_differs_from_640": diff["precision_differs"],
            "only_in_640": diff["only_in_batch1"], "only_here": diff["only_in_new"]}
    (RESULTS_DIR / "D2b_fp16.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))


def int8_path(args):
    return OUT_DIR.parent / "D2_onnx" / f"dfine-m_int8_{tag(args)}.onnx"


def tag(args):
    return f"1920x1088-{args.variant}-entropy-n{args.images}"


def quantize(args):
    import d2_quantize

    info = json.loads((RESULTS_DIR / "D2b_export.json").read_text())

    def check_source(path):
        sha = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        if sha != info["sha256"]:
            raise SystemExit(f"{path} is not the exported file")
        return sha

    d2_quantize.check_source, d2_quantize.preprocess = check_source, preprocess
    sys.argv = ["d2_quantize.py", "--onnx", info["file"], "--method", "entropy", "--images", str(args.images), "--experiment", "D2b",
                "--tag", tag(args), "--exclude", *VARIANTS[args.variant]]
    d2_quantize.main()


def label(args):
    return {"fp32": "1920x1088", "fp16": "1920x1088-autocast", "int8": tag(args)}[args.precision]


def engine(args):
    tf32 = "off" if args.precision == "fp32" else "on"
    key = f"tf32-{tf32}-{label(args)}-b{args.index}_trt-build_"
    ids = [r["run_id"] for r in map(json.loads, open(RESULTS_DIR / "D2b.jsonl")) if key in r["run_id"] and r["status"] == "valid"]
    if not ids:
        raise SystemExit(f"no engine {key}")
    return f"engines/{ids[-1]}.engine", tf32


def build(args):
    import build_trt
    from d2_engine import with_calib_method

    int8, seen = args.precision == "int8", []
    with_calib_method(build_trt, "entropy" if int8 else None, seen)
    path = int8_path(args) if int8 else MODELS[args.precision]
    build_trt.build(argparse.Namespace(
        onnx=str(path.relative_to(ROOT)), experiment="D2b", model="dfine-m", precision=args.precision,
        tf32="off" if args.precision == "fp32" else "on", variant=label(args), builds=3,
        quant_method={"fp32": None, "fp16": "modelopt-autocast", "int8": "modelopt-onnx-ptq"}[args.precision],
        calib_images=args.images if int8 else None, profile_iters=0, clock_mode="locked", lock_mhz=2505,
        note="input 1920x1088 (width x height), an extra reference outside the 640x640 protocol."), args.index)
    side = ROOT / "engines" / f"{seen[0]}.json"
    side.write_text(json.dumps(json.loads(side.read_text()) | {"calib_method": "entropy" if int8 else None, "input": [HEIGHT, WIDTH]}, indent=1) + "\n")


def shared(module, args, extra):
    from d2_engine import with_calib_method

    module.preprocess = preprocess
    with_calib_method(module, "entropy" if args.precision == "int8" else None)
    path, tf32 = engine(args)
    sys.argv = [module.__name__ + ".py", "--backend", "tensorrt", "--engine", path, "--experiment", "D2b", "--precision", args.precision,
                "--tf32", tf32, "--note", "input 1920x1088 (width x height).", *extra]
    module.main()


def evaluate(args):
    import eval_coco

    shared(eval_coco, args, [])


def latency(args):
    import latency as module

    shared(module, args, ["--clock-mode", "locked", "--lock-mhz", "2505"])


def ort_eval(args):
    import eval_coco

    import d2_diag

    eval_coco.preprocess = preprocess  # d2_diag.py's pre-processing looks the name up in eval_coco
    sys.argv = ["d2_diag.py", str(int8_path(args).relative_to(ROOT)), "--backend", "ort", "--label", "onnxruntime 1920x1088",
                "--out", str(RESULTS_DIR / "D2b_ort.jsonl")]
    d2_diag.main()


def profile(args):
    """Layer times of all builds, the three configurations in turn."""
    import d2_kademeli

    engines = []
    for args.index in (1, 2, 3):
        for args.precision in ("fp32", "fp16", "int8"):
            engines.append(engine(args)[0])
    d2_kademeli.profile_engines(engines, 200, "D2b_profile.jsonl")


def main():
    steps = {"export": export, "fp16": fp16, "quantize": quantize, "build": build, "eval": evaluate, "latency": latency,
             "ort-eval": ort_eval, "profile": profile}
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=steps)
    p.add_argument("--precision", choices=["fp32", "fp16", "int8"])
    p.add_argument("--variant", choices=VARIANTS, default="encoder-decoder-noattn-nocoord")
    p.add_argument("--images", type=int, choices=[128, 500], default=500)
    p.add_argument("--index", type=int, choices=[1, 2, 3], default=1)
    args = p.parse_args()
    if args.step in ("build", "eval", "latency") and not args.precision:
        p.error("--precision is required")
    steps[args.step](args)


if __name__ == "__main__":
    main()
