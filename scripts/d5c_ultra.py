# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5c: Ultralytics' own TensorRT INT8 export of YOLO26m, on its main branch without and with the head pattern patch.

Nothing is installed and no environment changes: Ultralytics main runs from third_party/ultralytics (and the patched copy
from third_party/ultralytics-patched, a git worktree of the same commit with reports/D5c_ultralytics_pr/head_pattern.patch
applied, never committed) through PYTHONPATH in the main environment; data/ultralytics_pr/env.sh sets it, with requests
and its dependencies copied from .condaenv-yolo, settings in data/ultralytics_pr/config (sync off) and YOLO_OFFLINE=true.

  python scripts/d5c_ultra.py setup                                  calibration set and data files
  python scripts/d5c_ultra.py export --tree main|patched --size 640  under scripts/gpu_run.sh (CPU calibration + build)
  python scripts/d5c_ultra.py val --tree main|patched                Ultralytics' val of the engine, 640, under the lock
  python scripts/d5c_ultra.py plain --tree main|patched --size S     the engine without Ultralytics' metadata header
  python scripts/d5c_ultra.py qdq --tree main|patched --size S       Q/DQ on the head's score path in the INT8 ONNX

Export settings, the same for both trees: format=engine, int8=True, nms=False (the NMS-free end-to-end head, the one D5
measures; Ultralytics' default nms=None exports raw outputs for external NMS and has no top-k), batch=1, device=0, the
recipe of modelopt_quantize_onnx as it is on main. Calibration data: data=calib.yaml whose val split is the 500 train2017
images of the seed 0 list (selection.pick, the D2 and D5 list), unlabelled; Ultralytics' loader letterboxes them.
Our evaluation of the engines: eval_coco.py on the plain engine (D5's shared code), run by d5_run-style commands in the
report's sequence; the 1088x1920 detection count with count1920 (.condaenv-yolo, D5b's 100 images).
Rows go to results/D5c_ultra.jsonl.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

MAIN = Path.home() / "projects/dfine-tensorrt-quantization"
WORK = MAIN / "data" / "ultralytics_pr"
TREES = {"main": MAIN / "third_party" / "ultralytics", "patched": MAIN / "third_party" / "ultralytics-patched"}
PY = MAIN / ".condaenv" / "bin" / "python"
SIZES = {"640": [640, 640], "1920": [1088, 1920]}
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "D5c_ultra.jsonl"


def env(tree):
    e = dict(os.environ)
    e.update({"PYTHONPATH": f"{TREES[tree]}:{WORK / 'site'}", "PYTHONNOUSERSITE": "1", "YOLO_OFFLINE": "true",
              "YOLO_AUTOINSTALL": "false", "YOLO_CONFIG_DIR": str(WORK / "config"), "MPLCONFIGDIR": str(WORK / "config")})
    return e


def write(row):
    row = {"date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **row}
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row, indent=1))


def head_commit(tree):
    git = lambda *a: subprocess.run(["git", "-C", str(TREES[tree]), *a], capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "diff_sha256": __import__("hashlib").sha256(git("diff").encode()).hexdigest(),
            "diff_files": git("diff", "--name-only").split()}


def setup(args):
    sys.path.insert(0, str(HERE))
    from selection import pick

    names = pick("train2017", 500, 0)
    images = WORK / "calib" / "images"
    images.mkdir(parents=True, exist_ok=True)
    for n in names:
        link = images / n
        if not link.exists():
            link.symlink_to(MAIN / "data" / "coco" / "train2017" / n)
    coco = (MAIN / "data" / "d5a_yolo" / "coco-val.yaml").read_text()
    head = coco.split("names:")[1]
    (WORK / "calib.yaml").write_text(f'path: "{WORK / "calib"}"\ntrain: images\nval: images\nnames:{head}')
    print(len(list(images.iterdir())), "calibration images,", WORK / "calib.yaml")


def run_dir(tree, size):
    return WORK / f"{tree}_{size}"


def export(args):
    d = run_dir(args.tree, args.size)
    d.mkdir(parents=True, exist_ok=True)
    weights = d / "yolo26m.pt"
    if not weights.exists():
        shutil.copyfile(MAIN / "data" / "weights" / "yolo26m.pt", weights)
    code = (f"from ultralytics import YOLO\n"
            f"f = YOLO({str(weights)!r}).export(format='engine', int8=True, imgsz={SIZES[args.size]}, data={str(WORK / 'calib.yaml')!r}, "
            f"batch=1, device=0, nms=False{', fraction=' + str(args.fraction) if args.fraction else ''})\nprint('EXPORTED', f)\n")
    t0 = time.perf_counter()
    p = subprocess.run([str(PY), "-c", code], cwd=d, env=env(args.tree), capture_output=True, text=True)
    seconds = time.perf_counter() - t0
    (d / "export.log").write_text(p.stdout + p.stderr)
    files = {f.name: f.stat().st_size for f in d.iterdir() if f.is_file()}
    write({"kind": "export", "tree": args.tree, "size": args.size, "ultralytics": head_commit(args.tree), "exit": p.returncode,
           "seconds": seconds, "fraction": args.fraction, "files": files, "log": str((d / "export.log").relative_to(MAIN))})
    if p.returncode:
        print((p.stdout + p.stderr)[-3000:], file=sys.stderr)
        sys.exit(p.returncode)


def val(args):
    d = run_dir(args.tree, "640")
    code = (f"from ultralytics import YOLO\nimport json\n"
            f"m = YOLO({str(d / 'yolo26m.engine')!r}).val(data={str(MAIN / 'data/d5a_yolo/coco-val.yaml')!r}, imgsz=640, batch=1, "
            f"device=0, plots=False, verbose=False)\n"
            f"print('METRICS', json.dumps({{'map50_95': float(m.box.map), 'map50': float(m.box.map50), 'speed': m.speed}}))\n")
    p = subprocess.run([str(PY), "-c", code], cwd=d, env=env(args.tree), capture_output=True, text=True)
    (d / "val.log").write_text(p.stdout + p.stderr)
    line = [x for x in p.stdout.splitlines() if x.startswith("METRICS ")]
    if p.returncode or not line:
        print((p.stdout + p.stderr)[-3000:], file=sys.stderr)
        sys.exit(p.returncode or 1)
    write({"kind": "ultralytics-val", "tree": args.tree, "size": "640", "ultralytics": head_commit(args.tree),
           "data": "data/d5a_yolo/coco-val.yaml (val2017, 5000 images)", **json.loads(line[0][8:])})


def plain(args):
    """Engine bytes after Ultralytics' header (4-byte little-endian JSON length, the JSON), plus build_trt.py's sidecar."""
    d = run_dir(args.tree, args.size)
    raw = (d / "yolo26m.engine").read_bytes()
    n = int.from_bytes(raw[:4], "little")
    meta = json.loads(raw[4:4 + n].decode())
    out_dir = HERE.parent / "engines"
    out = out_dir / f"D5c_ultra_yolo26m_int8_{args.tree}_{args.size}.engine"
    out.write_bytes(raw[4 + n:])
    sidecar = {"precision": "int8", "tf32": "on", "quant_method": f"ultralytics-main-{args.tree}-export", "calib_images": 500,
               "calib_method": "entropy", "engine_size_mb": len(raw[4 + n:]) / 2 ** 20, "build_time_s": None, "onnx_opset": None,
               "layer_precision_summary": "not available: Ultralytics builds without ProfilingVerbosity.DETAILED",
               "tag": f"ultra-{args.tree}-{args.size}", "build_run_id": f"ultralytics-export-{args.tree}-{args.size} (no build row: built by "
               "Ultralytics' export, data/ultralytics_pr/<tree>_<size>/export.log)", "note": "tf32: TensorRT 11.5's default (BuilderFlag.TF32 on, checked), "
               "which Ultralytics does not change", "ultralytics_metadata": meta}
    out.with_suffix(".json").write_text(json.dumps(sidecar, indent=1))
    print(out, len(raw) - 4 - n)


def qdq(args):
    import onnx

    d = run_dir(args.tree, args.size)
    cands = sorted(d.glob("*.onnx"))
    rows = {}
    for f in cands:
        g = onnx.load(str(f), load_external_data=False).graph
        q = [n.input[0] for n in g.node if n.op_type == "QuantizeLinear"]
        rows[f.name] = {"qdq_pairs": len(q), "score_path_qdq": [t for t in q if t.startswith("/model.23/") and "cv" not in t.split("/")[2]],
                        "one2one_cv3_qdq": sum("/one2one_cv3" in t for t in q)}
    write({"kind": "qdq", "tree": args.tree, "size": args.size, "onnx_files": rows})


def count1920(args):
    """Detections with score >= 0.5 on D5b's 100 val2017 images (selection.pick("val2017", 100, 0)) at 1088x1920."""
    sys.path.insert(0, str(HERE))
    import torch

    import pipeline
    from common import COCO_DIR
    from d5_yolo import use_size
    from selection import pick
    from yolo_pipeline import OUTPUTS, require_yolo_env

    require_yolo_env()
    use_size("1920")
    load, prepare, decode = pipeline.model_functions(pipeline.model_spec("yolo26m"), None)
    engine = HERE.parent / "engines" / f"D5c_ultra_yolo26m_int8_{args.tree}_1920.engine"
    b = pipeline.TrtBackend(engine, outputs=OUTPUTS)
    n = top = 0
    with torch.inference_mode():
        for name in pick("val2017", 100, 0):
            x, meta = prepare(load(COCO_DIR / "val2017" / name))
            y = b(x[None].cuda())[0].float().cpu()
            labels, boxes, scores = decode((y,), meta[None])
            n += int((scores[0] >= 0.5).sum())
            top = max(top, float(scores[0].max()) if len(scores[0]) else 0.0)
    write({"kind": "count1920", "tree": args.tree, "size": "1920", "engine": str(engine.relative_to(HERE.parent)), "images": 100,
           "detections_score_ge_0_5": n, "max_score": top})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["setup", "export", "val", "plain", "qdq", "count1920"])
    p.add_argument("--tree", choices=list(TREES), default="main")
    p.add_argument("--size", choices=list(SIZES), default="640")
    p.add_argument("--fraction", type=float, help="calibration share of the 500 images (1088x1920 only, memory)")
    args = p.parse_args()
    {"setup": setup, "export": export, "val": val, "plain": plain, "qdq": qdq, "count1920": count1920}[args.step](args)


if __name__ == "__main__":
    main()
