"""F1920c: FP16 and INT8 of the 1920x1088-adapted D-FINE-M (checkpoints/F1920/best.pth from F1920b), accuracy at 1920.

Every step follows the method of the batch 1 engines of D2b, D2 and D4 with the new weights:

  export    FP32 ONNX at 1920x1088, batch 1, as d2b_run.export: the EMA weights of best.pth in upstream's M model with
            eval_spatial_size [1088, 1920]; anchors and position embedding checked against an own calculation; ONNX
            Runtime (CPU) against PyTorch on 4 val2017 images. engines/F1920c/, results/F1920c_export.json
  fp16      ModelOpt AutoCast's FP16 conversion with D1's 73 FP32 nodes (results/autocast_D1.json), as D2b.
            results/F1920c_fp16.json
  quantize  entropy calibration, 500 train2017 images of D2's list with D2b's 1920x1088 pre-processing, every node (as
            D4's full 1920 calibration), ModelOpt gets a copy (d2_quantize.py). results/F1920c_quantize_<tag>.json
  derive    D2 final from it (d2_derive.py: backbone, attention MatMuls and coordinate nodes without Q/DQ). The quantized
            node set is compared with D2b's D2 final model
  build     one TensorRT build (--precision fp32|fp16|int8, --index 1 to 3) at the locked clock, rows in results/F1920c.jsonl
  eval      full val2017 mAP of a build with eval_coco.py and D2b's pre-processing (--final allows builds 2 and 3)
  ort       full val2017 mAP of the INT8 Q/DQ model in ONNX Runtime with the CUDA provider (d2_diag.py), results/F1920c_ort.jsonl
  paths     full val2017 mAP of an engine with three pre-processing paths that start from the same 1920x1080 uint8 frame
            (each val2017 image resized to 1920x1080 with PIL bilinear, as U1's frame set; not part of the paths):
              pil     d2b_run.preprocess (PIL bilinear 1080 -> 1088 through torchvision), U1's b0
              opencv  cv2.resize INTER_LINEAR, float / 255, U1's b0cv
              gpu     U1's fused CUDA kernel (Pillow's integer bilinear, bit for bit b0's input)
            Boxes are scaled from the 1920x1080 frame back to the original image. results/F1920c_paths.jsonl
  buildcheck  the 200 U1 frames through builds 1, 2 and 3 of a precision (b0's path); detections of builds 2 and 3
            against build 1 with D2's rule (U3's engine check). results/F1920c_build_check.jsonl
  batch2    INT8 engine with batch 2 (U3's method with the new scales): FP32 export with batch 2, ModelOpt placement
            without the D2 final nodes, every activation scale copied from the new D2 final model; one build; full
            val2017 mAP with eval batch 2. results/F1920c_batch2.json; the batch 2 files are deleted afterwards (--clean)
  latency   latency.py (model-only, graph column, end-to-end) of one engine, 1920x1088 pre-processing, rows in F1920c.jsonl
  round     latency of the new FP16 and INT8 builds and of D2b's builds 1-3 in turn, one session
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from common import COCO_DIR, RESULTS_DIR, ROOT, now, repo_commit

EXP = "F1920c"
HI = "1920x1088"
HEIGHT, WIDTH = 1088, 1920
FRAME_H, FRAME_W = 1080, 1920
OUT_DIR = ROOT / "engines" / "F1920c"
BEST = ROOT / "checkpoints" / "F1920" / "best.pth"
FP32 = OUT_DIR / f"dfine-m_{HI}_f1920_fp32.onnx"
FP16 = OUT_DIR / f"dfine-m_{HI}_f1920_fp16.onnx"
TAG_FULL = f"f1920-{HI}-entropy-n500"
D2_FINAL = "encoder-decoder-noattn-nocoord-entropy-n500"
TAG_FINAL = f"f1920-{HI}-{D2_FINAL}"
D2_STRIP = ["/model/backbone/", r".*self_attn/MatMul_[34]$", r"/model/decoder/decoder/(Add|Clip)(_\d+)?$", r".*cross_attn/(Add|Mul_\d+)$"]
LOCK_MHZ = 2505
SIZE_KEYS = ("decoder.anchors", "decoder.valid_mask")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def py(*cmd):
    print(now().strftime("%H:%M:%S"), " ".join(map(str, cmd)), flush=True)
    subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT, check=True, env=os.environ | {"PYTHONNOUSERSITE": "1"})


# ---------------------------------------------------------------- model and export

def load_model(weights=BEST):
    """Upstream's M model with eval_spatial_size [1088, 1920], EMA weights of an F1920 checkpoint, and d2b_run's check
    that anchors and position embedding belong to this size."""
    sys.path.insert(0, str(ROOT / "third_party" / "D-FINE"))
    from src.core import YAMLConfig

    from d2b_run import DFINE_DIR

    cfg = YAMLConfig(str(DFINE_DIR / "configs/dfine/dfine_hgnetv2_m_coco.yml"), eval_spatial_size=[HEIGHT, WIDTH])
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    state = ckpt["ema"]["module"]
    own = cfg.model.state_dict()
    other = [k for k, v in state.items() if k in own and own[k].shape != v.shape]
    if set(other) - set(SIZE_KEYS):
        raise SystemExit(f"weights of another size: {other}")
    result = cfg.model.load_state_dict({k: v for k, v in state.items() if k not in other}, strict=False)
    extra = [k for k in result.missing_keys if k not in SIZE_KEYS and not k.endswith("num_batches_tracked")]
    if extra or result.unexpected_keys:
        raise SystemExit(f"checkpoint does not fit: {extra} {result.unexpected_keys}")
    shapes = [(HEIGHT // s, WIDTH // s) for s in (8, 16, 32)]
    anchors = []
    for lvl, (h, w) in enumerate(shapes):
        for y in range(h):
            anchors.append(torch.stack([(torch.arange(w) + 0.5) / w, torch.full((w,), (y + 0.5) / h),
                                        torch.full((w,), 0.05 * 2**lvl), torch.full((w,), 0.05 * 2**lvl)], 1))
    anchors = torch.cat(anchors)
    ok = ((anchors > 0.01) & (anchors < 0.99)).all(1, keepdim=True)
    anchors = torch.where(ok, torch.log(anchors / (1 - anchors)), torch.inf)
    made = cfg.model.decoder.anchors[0]
    same = torch.isinf(anchors) == torch.isinf(made)
    close = float((anchors - made)[torch.isfinite(anchors)].abs().max())
    h, w = shapes[2]
    omega = 1.0 / 10000.0 ** (torch.arange(64) / 64)
    y, x = torch.arange(h).repeat_interleave(w)[:, None] * omega, torch.arange(w).repeat(h)[:, None] * omega
    pos = torch.cat([y.sin(), y.cos(), x.sin(), x.cos()], 1)
    info = {"weights": os.path.relpath(weights, ROOT), "weights_sha256": sha(weights), "weights_from": ckpt.get("stage"),
            "global_iter": ckpt.get("global_iter"), "eval_spatial_size": [HEIGHT, WIDTH], "loaded_from_checkpoint_size_keys": [k for k in SIZE_KEYS if k not in other],
            "anchors_max_diff_from_own_calculation": close, "anchors_same_invalid_positions": bool(same.all()),
            "position_embedding_max_diff_from_own_calculation": float((pos - cfg.model.encoder.pos_embed2[0]).abs().max())}
    if not same.all() or close > 1e-3 or info["position_embedding_max_diff_from_own_calculation"] > 1e-3:
        raise SystemExit(f"anchors or position embedding do not belong to this size: {info}")
    return cfg.model.deploy().eval(), info


def export_onnx(path, batch):
    import onnx
    import onnxruntime as ort
    from PIL import Image

    from d2b_run import preprocess
    from export_onnx import RawOutputs
    from selection import pick

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    net, info = load_model()
    model = RawOutputs(net).eval()
    with torch.inference_mode():
        torch.onnx.export(model, (torch.rand(batch, 3, HEIGHT, WIDTH),), str(path), opset_version=19, dynamo=False,
                          do_constant_folding=True, input_names=["images"], output_names=["pred_logits", "pred_boxes"])
    m = onnx.load(str(path))
    onnx.checker.check_model(m, full_check=True)
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    diffs, files = [], pick("val2017", 4, 0)
    for i in range(0, 4, batch):
        xs = []
        for name in files[i:i + batch]:
            with Image.open(COCO_DIR / "val2017" / name) as img:
                xs.append(preprocess(img))
        x = torch.stack(xs)
        with torch.inference_mode():
            a = model(x)
        b = s.run(None, {"images": x.contiguous().numpy()})
        for j, name in enumerate(files[i:i + batch]):
            conf = (a[0][j].sigmoid().amax(-1) >= 0.3).numpy()
            diffs.append({"image": name, "confident": int(conf.sum()),
                          "max_logit_diff": float(np.abs(a[0][j].numpy() - b[0][j])[conf].max(initial=0)),
                          "max_box_diff": float(np.abs(a[1][j].numpy() - b[1][j])[conf].max(initial=0))})
    one = onnx.load(str(ROOT / "engines/D2b/dfine-m_1920x1088_fp32.onnx"))
    names = lambda g: [(n.op_type, n.name) for n in g.graph.node]
    return info | {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "batch": batch,
                   "file": os.path.relpath(path, ROOT), "sha256": sha(path), "nodes": len(m.graph.node),
                   "same_node_names_as_d2b": names(m) == names(one), "onnx_against_pytorch_cpu": diffs}


def export(args):
    info = export_onnx(FP32, 1)
    (RESULTS_DIR / f"{EXP}_export.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))


def check_fp32():
    info = json.loads((RESULTS_DIR / f"{EXP}_export.json").read_text())
    if sha(FP32) != info["sha256"]:
        raise SystemExit(f"{FP32} is not the exported file")
    return info


def fp16(args):
    import onnx
    from modelopt.onnx.autocast.convert import convert_to_f16

    from d2_batch import differences

    check_fp32()
    d1 = json.loads((RESULTS_DIR / "autocast_D1.json").read_text())
    names = [n["node"] for n in d1["fp32_nodes"]]
    source = onnx.load(str(FP32))
    have = {n.name for n in source.graph.node}
    model = convert_to_f16(source, keep_io_types=True, nodes_to_exclude=[f"^{re.escape(n)}$" for n in names])
    onnx.save(model, str(FP16))
    onnx.checker.check_model(str(FP16))
    diff = differences(model, onnx.load(str(ROOT / "engines/D2b/dfine-m_1920x1088_fp16.onnx")), 1)
    info = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "file": os.path.relpath(FP16, ROOT), "sha256": sha(FP16),
            "source": os.path.relpath(FP32, ROOT), "source_sha256": sha(FP32), "fp32_nodes_from": "results/autocast_D1.json",
            "fp32_nodes": len(names), "names_not_in_this_graph": [n for n in names if n not in have],
            "precision_differs_from_d2b_fp16": diff["precision_differs"]}
    (RESULTS_DIR / f"{EXP}_fp16.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))


def quantize(args):
    import d2_quantize
    from d2b_run import preprocess

    info = check_fp32()

    def check_source(path):
        if sha(ROOT / path) != info["sha256"]:
            raise SystemExit(f"{path} is not the exported file")
        return info["sha256"]

    d2_quantize.check_source, d2_quantize.preprocess = check_source, preprocess
    sys.argv = ["d2_quantize.py", "--onnx", os.path.relpath(FP32, ROOT), "--method", "entropy", "--images", "500", "--experiment", EXP,
                "--tag", TAG_FULL]
    d2_quantize.main()


def derive(args):
    py("scripts/d2_derive.py", "--base", f"{EXP}_quantize_{TAG_FULL}.json", "--strip", *D2_STRIP, "--tag", TAG_FINAL, "--experiment", EXP)
    new = json.loads((RESULTS_DIR / f"{EXP}_quantize_{TAG_FINAL}.json").read_text())
    old = json.loads((RESULTS_DIR / f"D2b_quantize_{HI}-{D2_FINAL}.json").read_text())
    same = set(new["nodes_selected_names"]) == set(old["nodes_selected_names"])
    out = {"date": now().isoformat(timespec="seconds"), "nodes_selected": new["nodes_selected"], "d2b_nodes_selected": len(old["nodes_selected_names"]),
           "same_quantized_nodes_as_d2b": same, "only_new": sorted(set(new["nodes_selected_names"]) - set(old["nodes_selected_names"]))[:20],
           "only_d2b": sorted(set(old["nodes_selected_names"]) - set(new["nodes_selected_names"]))[:20]}
    (RESULTS_DIR / f"{EXP}_derive_check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out)


# ---------------------------------------------------------------- engines

def variant(precision, batch=1):
    v = {"fp32": f"{HI}-f1920", "fp16": f"{HI}-f1920-autocast", "int8": TAG_FINAL}[precision]
    return v + (f"-bs{batch}" if batch > 1 else "")


def model_file(precision):
    if precision == "fp32":
        return FP32, check_fp32()["sha256"], None
    if precision == "fp16":
        rec = json.loads((RESULTS_DIR / f"{EXP}_fp16.json").read_text())
        return ROOT / rec["file"], rec["sha256"], rec
    rec = json.loads((RESULTS_DIR / f"{EXP}_quantize_{TAG_FINAL}.json").read_text())
    return ROOT / rec["output"], rec["output_sha256"], rec


def build(args):
    import build_trt
    from d2_engine import with_calib_method

    path, expected, rec = model_file(args.precision)
    if sha(path) != expected:
        raise SystemExit(f"{path} is not the recorded model")
    int8 = args.precision == "int8"
    seen = []
    with_calib_method(build_trt, "entropy" if int8 else None, seen)
    build_trt.build(argparse.Namespace(
        onnx=os.path.relpath(path, ROOT), experiment=EXP, model="dfine-m", precision=args.precision,
        tf32="off" if args.precision == "fp32" else "on", variant=variant(args.precision), builds=1 if args.precision == "fp32" else 3,
        quant_method={"fp32": None, "fp16": "modelopt-autocast", "int8": "modelopt-onnx-ptq"}[args.precision],
        calib_images=500 if int8 else None, profile_iters=0, clock_mode="locked", lock_mhz=LOCK_MHZ,
        note=f"F1920 weights ({os.path.relpath(BEST, ROOT)} sha256 {sha(BEST)}), input {HI}, model sha256 {expected}."), args.index)
    side = ROOT / "engines" / f"{seen[0]}.json"
    side.write_text(json.dumps(json.loads(side.read_text()) | {"calib_method": "entropy" if int8 else None}, indent=1) + "\n")


def engines(precision, batch=1):
    import d4_run

    tf32 = "off" if precision == "fp32" else "on"
    out = {}
    for r in d4_run.rows(f"{EXP}.jsonl"):
        m = re.search(rf"_{precision}_tf32-{tf32}-{re.escape(variant(precision, batch))}-b(\d)_trt-build_", r["run_id"])
        if m and r["status"] == "valid" and r["clock_mode"] == "locked":
            out[int(m.group(1))] = f"engines/{r['run_id']}.engine"
    return [out[i] for i in sorted(out)]


def evaluate(args):
    import d4_run
    import eval_coco
    from d2_engine import with_calib_method

    engine = args.engine or engines(args.precision, args.batch)[args.index - 1]
    info = json.loads((ROOT / engine).with_suffix(".json").read_text())
    with_calib_method(eval_coco, info.get("calib_method"))
    d4_run.use_1920_preprocess(eval_coco)
    sys.argv = ["eval_coco.py", "--backend", "tensorrt", "--engine", engine, "--experiment", EXP, "--precision", info["precision"],
                "--tf32", "off" if info["precision"] == "fp32" else "on", "--eval-batch", str(args.batch), "--final",
                "--note", f"F1920 weights, {HI}. {args.note}"]
    eval_coco.main()


def ort(args):
    import d2_diag
    import d4_run
    import eval_coco

    path, expected, _ = model_file("int8")
    if sha(path) != expected:
        raise SystemExit("INT8 model changed")
    d4_run.use_1920_preprocess(eval_coco)
    sys.argv = ["d2_diag.py", os.path.relpath(path, ROOT), "--backend", "ort", "--label", f"onnxruntime {HI} F1920",
                "--out", str(RESULTS_DIR / f"{EXP}_ort.jsonl")]
    d2_diag.main()


# ---------------------------------------------------------------- pre-processing paths

class FrameSet(torch.utils.data.Dataset):
    """val2017 image -> 1920x1080 uint8 RGB frame (PIL bilinear, U1's frame method), and the engine input of a CPU path."""

    def __init__(self, coco, path):
        self.items = [(i, coco.imgs[i]["file_name"]) for i in sorted(coco.imgs)]
        self.path = path

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image

        image_id, name = self.items[i]
        with Image.open(COCO_DIR / "val2017" / name) as img:
            size = torch.tensor(img.size)
            frame = np.asarray(img.convert("RGB").resize((FRAME_W, FRAME_H), Image.BILINEAR))
        if self.path == "pil":
            from d2b_run import preprocess

            x = preprocess(Image.fromarray(frame))
        elif self.path == "opencv":
            import cv2

            x = torch.from_numpy(cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)).permute(2, 0, 1).float().div_(255.0).contiguous()
        else:
            x = torch.from_numpy(frame.copy())
        return image_id, size, x


class GpuPath:
    """U1's fused pre-processing kernel (Pillow's integer bilinear 1080 -> 1088, / 255 through a CPU-made table)."""

    def __init__(self):
        import cupy

        import u1_run
        from u1_fused import SOURCE

        self.cp = cupy
        self.kernel = cupy.RawKernel(SOURCE, "pre")
        rows, weights = u1_run.pil_bilinear_coeffs(FRAME_H, HEIGHT)
        self.rows = torch.from_numpy(rows).cuda().contiguous()
        self.weights = torch.from_numpy(weights).to(torch.int32).cuda().contiguous()
        self.lut = (torch.arange(256, dtype=torch.uint8).float() / 255.0).cuda()

    def __call__(self, frame):
        cp = self.cp
        u8 = frame.cuda().contiguous()
        x = torch.empty((1, 3, HEIGHT, WIDTH), dtype=torch.float32, device="cuda")
        args = (cp.asarray(u8), cp.asarray(self.rows), cp.asarray(self.weights), cp.asarray(self.lut), cp.asarray(x),
                cp.int32(HEIGHT), cp.int32(FRAME_W), cp.int32(self.rows.shape[1]))
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
        self.kernel(((FRAME_W + 255) // 256, HEIGHT), (256,), args, stream=stream)
        return x


def paths(args):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    from pipeline import COCO_IDS, TrtBackend, postprocess

    engine = args.engine or engines(args.precision)[0]
    coco = COCO(str(COCO_DIR / "annotations/instances_val2017.json"))
    loader = torch.utils.data.DataLoader(FrameSet(coco, args.path), batch_size=1, num_workers=8)
    backend = TrtBackend(engine)
    gpu = GpuPath() if args.path == "gpu" else None
    frame_size = torch.tensor([[FRAME_W, FRAME_H]]).cuda()
    dets = []
    with torch.inference_mode():
        for n, (ids, sizes, x) in enumerate(loader):
            x = gpu(x[0]) if gpu else x.cuda()
            labels, boxes, scores = postprocess(*backend(x), frame_size)
            scale = (sizes.cuda().float() / frame_size.float()).repeat(1, 2)[:, None]
            boxes = boxes * scale
            boxes[..., 2:] -= boxes[..., :2]
            dets += [{"image_id": int(ids[0]), "category_id": COCO_IDS[c], "bbox": b, "score": s}
                     for c, b, s in zip(labels[0].tolist(), boxes[0].tolist(), scores[0].tolist())]
            if n % 1000 == 0:
                print(f"{n}/{len(loader)}", flush=True)
    ev = COCOeval(coco, coco.loadRes(dets), "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    info = json.loads((ROOT / engine).with_suffix(".json").read_text())
    row = {"run_id": f"F1920c_paths_{info['precision']}_{args.path}_{now():%Y%m%d-%H%M%S}", "date": now().isoformat(timespec="seconds"),
           "repo_commit": repo_commit(), "experiment": EXP, "precision": info["precision"], "engine": engine, "build_run_id": info["build_run_id"],
           "path": args.path, "frames": "val2017 image -> 1920x1080 uint8 RGB with PIL bilinear (U1's frame method), not part of the path",
           "images": len(loader), "map50_95": ev.stats[0], "map50": ev.stats[1], "ap_small": ev.stats[3], "ap_medium": ev.stats[4],
           "ap_large": ev.stats[5], "status": "valid", "note": args.note}
    with open(RESULTS_DIR / f"{EXP}_paths.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(row["run_id"], row["map50_95"])


# ---------------------------------------------------------------- build check

def buildcheck(args):
    from PIL import Image

    import u1_run
    from pipeline import TrtBackend, postprocess

    frames = u1_run.load_frames()
    es = engines(args.precision)
    size = torch.tensor([[FRAME_W, FRAME_H]])

    def run(engine):
        b = TrtBackend(engine)
        out = []
        with torch.inference_mode():
            for f in frames:
                logits, boxes = b(u1_run.d2b_preprocess(Image.fromarray(f))[None].cuda())
                labels, bx, scores = postprocess(logits.float().cpu(), boxes.float().cpu(), size)
                out.append((labels[0], bx[0], scores[0]))
        del b
        torch.cuda.empty_cache()
        return out

    ref = run(es[0])
    row = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "experiment": EXP, "precision": args.precision,
           "frames": len(frames), "frames_file": os.path.relpath(u1_run.FRAMES, ROOT), "engines": es,
           "rule": "detection with score >= 0.5 found again: same class, IoU >= 0.9, score within 0.05", "status": "valid"}
    for i, e in enumerate(es[1:], start=2):
        got = run(e)
        row[f"build{i}_against_build1"] = u1_run.compare(ref, got)
        row[f"build{i}_same_bytes_frames"] = sum(all(torch.equal(a, b) for a, b in zip(x, y)) for x, y in zip(ref, got))
    with open(RESULTS_DIR / f"{EXP}_build_check.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row, indent=1))


# ---------------------------------------------------------------- batch 2

def batch2(args):
    """U3's method (d2_batch.int8) with the new records: placement on the batch 2 export, scales of the new D2 final model."""
    import onnx
    from importlib import import_module

    from onnx import numpy_helper
    from onnxruntime.quantization.calibrate import CalibrationDataReader
    from PIL import Image

    from d2_batch import differences, is_weight, qdq
    from d2b_run import preprocess
    from selection import pick

    if args.clean:
        gone = []
        for p in list(OUT_DIR.glob("*_b2.onnx")) + list((ROOT / "engines").glob(f"{EXP}_dfine-m_int8_tf32-on-{variant('int8', 2)}-b*")):
            gone.append([os.path.relpath(p, ROOT), p.stat().st_size])
            p.unlink()
        rec = json.loads((RESULTS_DIR / f"{EXP}_batch2.json").read_text()) | {"deleted": gone, "deleted_at": now().isoformat(timespec="seconds")}
        (RESULTS_DIR / f"{EXP}_batch2.json").write_text(json.dumps(rec, indent=1) + "\n")
        return print(gone)
    fp32 = OUT_DIR / f"dfine-m_{HI}_f1920_fp32_b2.onnx"
    int8 = OUT_DIR / f"dfine-m_int8_{TAG_FINAL}_b2.onnx"
    exp = export_onnx(fp32, 2)
    mq = import_module("modelopt.onnx.quantization.quantize")
    rec = json.loads((RESULTS_DIR / f"{EXP}_quantize_{TAG_FINAL}.json").read_text())
    full = json.loads((RESULTS_DIR / f"{EXP}_quantize_{TAG_FULL}.json").read_text())
    out_of = sorted(set(full["nodes_selected_names"]) - set(rec["nodes_selected_names"]))
    names = pick("train2017", 2, 0)

    def one_batch():
        xs = []
        for n in names:
            with Image.open(COCO_DIR / "train2017" / n) as img:
                xs.append(preprocess(img)[None].numpy())
        return {"images": np.concatenate(xs)}

    class OneBatch(CalibrationDataReader):
        def __init__(self):
            super().__init__()
            self.served = False

        def get_first(self):
            return one_batch()

        def get_next(self):
            if self.served:
                return None
            self.served = True
            return one_batch()

        def rewind(self):
            self.served = False

    with tempfile.TemporaryDirectory(prefix="f1920c_b2_") as tmp:
        source, made = shutil.copyfile(fp32, Path(tmp) / "in.onnx"), Path(tmp) / "out.onnx"
        mq.quantize(str(source), calibration_method="max", calibration_data_reader=OneBatch(), output_path=str(made),
                    nodes_to_exclude=[f"^{re.escape(n)}$" for n in out_of])
        model = onnx.load(str(made))
    ref = onnx.load(str(ROOT / rec["output"]))
    scales = qdq(ref)[0]
    init = {t.name: t for t in model.graph.initializer}
    quantized = {n.output[0]: n.input[0] for n in model.graph.node if n.op_type == "QuantizeLinear"}
    weight = is_weight(model)
    copied = 0
    for n in model.graph.node:
        tensor = n.input[0] if n.op_type == "QuantizeLinear" else quantized.get(n.input[0]) if n.op_type == "DequantizeLinear" else None
        if tensor in scales and not weight(tensor):
            init[n.input[1]].CopyFrom(numpy_helper.from_array(scales[tensor], n.input[1]))
            copied += 1
    diff = differences(model, ref, 2)
    bad = {k: diff[k] for k in ("activation_scales_differ", "weight_scales_differ", "q_and_dq_scale_unequal", "quantized_inputs_differ",
                                "precision_differs") if diff[k]}
    if bad:
        raise SystemExit(f"the batch 2 model does not match batch 1: {json.dumps(bad)[:1500]}")
    onnx.save(model, str(int8))
    onnx.checker.check_model(str(int8))
    out = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "export": {k: v for k, v in exp.items() if k != "onnx_against_pytorch_cpu"},
           "export_onnx_against_pytorch_cpu": exp["onnx_against_pytorch_cpu"], "output": os.path.relpath(int8, ROOT), "output_sha256": sha(int8),
           "scales_from": f"{EXP}_quantize_{TAG_FINAL}.json", "nodes_left_out": len(out_of), "scale_initializers_copied": copied,
           "against_batch1": {k: v for k, v in diff.items()}}
    (RESULTS_DIR / f"{EXP}_batch2.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(diff, indent=1)[:2000])


def build2(args):
    import build_trt
    from d2_engine import with_calib_method

    rec = json.loads((RESULTS_DIR / f"{EXP}_batch2.json").read_text())
    path = ROOT / rec["output"]
    if sha(path) != rec["output_sha256"]:
        raise SystemExit("batch 2 model changed")
    seen = []
    with_calib_method(build_trt, "entropy", seen)
    build_trt.build(argparse.Namespace(
        onnx=os.path.relpath(path, ROOT), experiment=EXP, model="dfine-m", precision="int8", tf32="on", variant=variant("int8", 2), builds=1,
        quant_method="modelopt-onnx-ptq", calib_images=500, profile_iters=0, clock_mode="locked", lock_mhz=LOCK_MHZ,
        note=f"F1920 weights, input {HI}, fixed batch 2, record results/{EXP}_batch2.json."), 1)
    side = ROOT / "engines" / f"{seen[0]}.json"
    side.write_text(json.dumps(json.loads(side.read_text()) | {"calib_method": "entropy", "batch": 2}, indent=1) + "\n")


# ---------------------------------------------------------------- latency

def latency(args):
    import d4_run
    import latency as shared
    from d2_engine import with_calib_method

    info = json.loads((ROOT / args.engine).with_suffix(".json").read_text())
    if info.get("clock_mode") not in ("locked", None):
        raise SystemExit("engine was not built at the locked clock")
    with_calib_method(shared, info.get("calib_method"))
    d4_run.use_1920_preprocess(shared)
    sys.argv = ["latency.py", "--backend", "tensorrt", "--engine", args.engine, "--experiment", EXP, "--precision", info["precision"],
                "--tf32", "on", "--clock-mode", "locked", "--lock-mhz", str(LOCK_MHZ), "--note", args.note]
    shared.main()


def round_(args):
    import d4_run

    rid = now().strftime("%Y%m%d-%H%M%S")
    plan = [("f1920-fp16", engines("fp16")), ("f1920-int8", engines("int8")), ("d2b-fp16", d4_run.group("fp16-1920")),
            ("d2b-int8", d4_run.group("d2final-1920"))]
    for name, es in plan:
        if len(es) != 3:
            raise SystemExit(f"{name}: {len(es)} builds")
    for i in range(3):
        for name, es in plan:
            py("scripts/f1920c_run.py", "latency", "--engine", es[i], "--note", f"{name}, build {i + 1}. F1920c latency round {rid}.")


def main():
    steps = {"export": export, "fp16": fp16, "quantize": quantize, "derive": derive, "build": build, "eval": evaluate, "ort": ort,
             "paths": paths, "buildcheck": buildcheck, "batch2": batch2, "build2": build2, "latency": latency, "round": round_}
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=steps)
    p.add_argument("--precision", choices=["fp32", "fp16", "int8"])
    p.add_argument("--index", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--engine")
    p.add_argument("--path", choices=["pil", "opencv", "gpu"])
    p.add_argument("--clean", action="store_true")
    p.add_argument("--note", default="")
    args = p.parse_args()
    steps[args.step](args)


if __name__ == "__main__":
    main()
