# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5: TensorRT engines of YOLO26m through the shared scripts, the same path as D-FINE. Every command uses the GPU:
run it under scripts/gpu_run.sh. --dry-run prints the shared script's command and stops.

  build    build_trt.py, 3 builds at the locked clock (main environment)
  attn     d5_attncheck.py on build 1 (.condaenv-yolo): TensorRT against ONNX Runtime on 100 fixed val2017 images, D2's
           detection table with the reasons of the unmatched detections, and the fused attention kernels of the layer
           dump. Reported only (Taylan's second decision of 2026-12-17).
  mapgate  d5_attncheck.py map, INT8 configurations: |mAP(TensorRT) - mAP(ONNX Runtime)| above 0.5 points, or mAP more
           than 3 points below the FP16 engine's, exits with status 3 and so stops the plan
  eval     eval_coco.py --model yolo26m on build 1, COCO val2017 at 640x640 only (.condaenv-yolo, OpenCV)
  latency  latency.py --model yolo26m, clock locked at 2505 MHz (.condaenv-yolo). At 1088x1920 the shared scripts get
           this size's pre-processing while they run (d5_yolo.use_size), as d2b_run.py does for D-FINE.
  ort      full val2017 mAP of a Q/DQ model in ONNX Runtime at 640x640 (.condaenv-yolo): eval_coco.py in this process with
           an ONNX Runtime backend, CUDA provider through scripts/d5_ortcuda.py (Taylan, 2026-12-17), graph optimizations
           off as D2's ONNX Runtime check (d2_diag.py), so Q/DQ runs as quantize and dequantize. Pre-processing,
           post-processing and scoring are eval_coco.py's. Uses the GPU: under scripts/gpu_run.sh. Rows go to
           results/D5_ort.jsonl.

Configurations (--config), the ONNX models of d5_export.py, d5_fp16.py and d5_quantize.py:
  fp32              TF32 off, as D-FINE's FP32 reference
  fp16              ModelOpt AutoCast, TF32 on as D1
  int8-entropy      ModelOpt PTQ, D2's settings, entropy, 500 images, TF32 on as D2
  int8-ultralytics  ModelOpt PTQ with Ultralytics' recipe (its exclusions), same 500 images, TF32 on
  int8-<recipe>-attnfp16  the 1088x1920 INT8 configuration of that recipe at 640x640 (d5_derive.py): the attention MatMuls
                    ModelOpt leaves in float at 1088x1920 lose their Q/DQ, the scales are the 640x640 model's. 640x640
                    only, its mAP on build 1; a second build only for the attention check
  int8-<recipe>+score-fp16  D5b: that recipe's INT8 model with the Q/DQ pairs of the head's score path taken away
                    (d5b_derive.py), both sizes, 3 builds
Rows go to results/D5.jsonl, layer dumps to results/layers/D5_*.json.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from common import ROOT
from d5_yolo import CALIB_IMAGES, SIZES, onnx_path, tag

MAIN = Path.home() / "projects/dfine-tensorrt-quantization"
PY_MAIN, PY_YOLO = MAIN / ".condaenv/bin/python", MAIN / ".condaenv-yolo/bin/python"
EXPERIMENT, LOCK_MHZ = "D5", 2505
CONFIGS = {
    "fp32": {"onnx": "fp32", "precision": "fp32", "tf32": "off", "quant": None, "calib": None},
    "fp16": {"onnx": "fp16", "precision": "fp16", "tf32": "on", "quant": "modelopt-autocast", "calib": None},
    "int8-entropy": {"onnx": f"int8-entropy-n{CALIB_IMAGES}", "precision": "int8", "tf32": "on", "quant": "modelopt-onnx-ptq", "calib": "entropy"},
    "int8-ultralytics": {"onnx": f"int8-ultralytics-n{CALIB_IMAGES}", "precision": "int8", "tf32": "on",
                         "quant": "modelopt-onnx-ptq-ultralytics-recipe", "calib": "entropy"},
}
for _r in ("entropy", "ultralytics"):
    # D5b: the recipe plus a correction, both sizes, 3 builds (scripts/d5b_derive.py)
    CONFIGS[f"int8-{_r}+score-fp16"] = CONFIGS[f"int8-{_r}"] | {"onnx": f"int8-{_r}+score-fp16-n{CALIB_IMAGES}",
                                                                "quant": CONFIGS[f"int8-{_r}"]["quant"] + "+score-path-float"}
    CONFIGS[f"int8-{_r}-attnfp16"] = CONFIGS[f"int8-{_r}"] | {"onnx": f"int8-{_r}-attnfp16-n{CALIB_IMAGES}", "derived": True,
                                                              "quant": CONFIGS[f"int8-{_r}"]["quant"] + "-1920-attention-fp16"}


# D5c: one block of int8-ultralytics+score-fp16 in float (scripts/d5c_derive.py; the names must match its BLOCKS).
# One build for mAP; --builds 3 again for the variants whose latency is measured, and then build i is the newest one.
D5C_BLOCKS = ["backbone", "c2psa", "neck", "head", "b-p2", "b-p3", "b-p4", "b-p5", "n-td4", "n-td3", "n-bu4", "n-bu5",
              "h-box", "h-cls", "c-attn", "c-rest"]
for _b in D5C_BLOCKS:
    CONFIGS[f"int8-ultralytics+score-fp16+{_b}-fp16"] = CONFIGS["int8-ultralytics+score-fp16"] | {
        "onnx": f"int8-ultralytics+score-fp16+{_b}-fp16-n{CALIB_IMAGES}", "d5c": True,
        "quant": CONFIGS["int8-ultralytics+score-fp16"]["quant"] + f"+{_b}-float"}


def variant(args):
    return f"{tag(args.size)}-{args.config}"


def engine(args, index):
    c = CONFIGS[args.config]
    found = sorted((ROOT / "engines").glob(f"{EXPERIMENT}_yolo26m_{c['precision']}_tf32-{c['tf32']}-{variant(args)}-b{index}_trt-build_*.engine"))
    if len(found) > 1 and c.get("d5c"):
        return found[-1]  # the newest: names end with the build time
    if len(found) != 1:
        raise SystemExit(f"expected one engine for build {index} of {variant(args)}, found {len(found)}")
    return found[-1]


def yolo_env():
    env = dict(os.environ)
    for line in subprocess.run(["bash", "-c", f"source {MAIN}/scripts/d5a_env.sh && env"], capture_output=True, text=True, check=True).stdout.splitlines():
        k, _, v = line.partition("=")
        if k in ("PATH", "PYTHONNOUSERSITE", "YOLO_OFFLINE", "YOLO_AUTOINSTALL", "YOLO_CONFIG_DIR", "MPLCONFIGDIR"):
            env[k] = v
    return env


def run(cmd, args, env=None):
    print(" ".join(map(str, cmd)), flush=True)
    if not args.dry_run:
        subprocess.run(list(map(str, cmd)), cwd=ROOT, env=env, check=True)


def derived_640(args):
    if CONFIGS[args.config].get("derived") and args.size != "640":
        raise SystemExit(f"{args.config} is a 640x640 model")


def build(args):
    c = CONFIGS[args.config]
    derived_640(args)
    builds = "2" if c.get("derived") else "3"  # derived: build 2 only for d5_attncheck.py's build to build share
    if c.get("d5c"):
        builds = str(args.builds or 1)
    cmd = [PY_MAIN, "scripts/build_trt.py", onnx_path(args.size, c["onnx"]).relative_to(ROOT), "--experiment", EXPERIMENT,
           "--model", "yolo26m", "--precision", c["precision"], "--tf32", c["tf32"], "--variant", variant(args), "--builds", builds,
           "--clock-mode", "locked", "--lock-mhz", LOCK_MHZ, "--note", f"YOLO26m NMS-free head, input {tag(args.size)}."]
    if c["quant"]:
        cmd += ["--quant-method", c["quant"]]
    if c["calib"]:
        cmd += ["--calib-method", c["calib"], "--calib-images", CALIB_IMAGES]
    run(cmd, args)


def evaluate(args):
    if args.size != "640":
        raise SystemExit("accuracy is measured at 640x640 only")
    c = CONFIGS[args.config]
    cmd = [PY_YOLO, "scripts/eval_coco.py", "--model", "yolo26m", "--backend", "tensorrt", "--engine", engine(args, args.index).relative_to(ROOT),
           "--precision", c["precision"], "--tf32", c["tf32"], "--experiment", EXPERIMENT]
    run(cmd + (["--final"] if args.index > 1 else []), args, yolo_env())


def latency(args):
    c = CONFIGS[args.config]
    if c.get("derived"):
        raise SystemExit(f"{args.config} is for mAP only")
    cmd = [PY_YOLO, "scripts/d5_run.py", "_latency", "--size", args.size, "--", "--model", "yolo26m", "--backend", "tensorrt",
           "--engine", engine(args, args.index).relative_to(ROOT), "--precision", c["precision"], "--tf32", c["tf32"],
           "--experiment", EXPERIMENT, "--clock-mode", "locked", "--lock-mhz", LOCK_MHZ, "--note", f"input {tag(args.size)}."]
    run(cmd, args, yolo_env())


def attn(args):
    derived_640(args)
    run([PY_YOLO, "scripts/d5_attncheck.py", "--config", args.config, "--size", args.size], args, yolo_env())


def mapgate(args):
    run([PY_YOLO, "scripts/d5_attncheck.py", "map", "--config", args.config], args, yolo_env())


def ort(args):
    if args.size != "640":
        raise SystemExit("accuracy is measured at 640x640 only")
    c = CONFIGS[args.config]
    if c["precision"] != "int8":
        raise SystemExit("the ONNX Runtime check is for the Q/DQ models")
    model = onnx_path(args.size, c["onnx"]).relative_to(ROOT)
    run([PY_YOLO, "scripts/d5_run.py", "_ort", str(model), args.config], args, yolo_env())


def ort_inprocess(model, config):
    """In .condaenv-yolo: eval_coco.py with an ONNX Runtime backend instead of a TensorRT engine."""
    import torch

    import eval_coco
    from d5_ortcuda import OrtCuda

    session = OrtCuda(ROOT / model)
    if session.input_name != "images":
        raise SystemExit(f"input {session.input_name}, expected images")

    class Ort:
        def __call__(self, images):
            return tuple(torch.from_numpy(o).to(images.device) for o in session(images.cpu().numpy()))

    note = f"ONNX Runtime: {session.describe()}, Q/DQ model {model} ({config}). YOLO26m NMS-free head, input 640x640. "
    eval_coco.make_backend = lambda args: Ort()
    eval_coco.run_kind = lambda args, what: f"{config}_onnxruntime-{what}"
    eval_coco.backend_note = lambda args: note
    sys.argv = ["eval_coco.py", "--model", "yolo26m", "--backend", "torch", "--precision", "int8", "--experiment", f"{EXPERIMENT}_ort"]
    eval_coco.main()
    session.close()


def latency_inprocess(size, rest):
    """In .condaenv-yolo: latency.py with this size's pre-processing."""
    import latency as module
    from d5_yolo import use_size

    if size != "640":
        use_size(size)
    sys.argv = ["latency.py", *rest]
    module.main()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_ort":
        return ort_inprocess(sys.argv[2], sys.argv[3])
    if len(sys.argv) > 1 and sys.argv[1] == "_latency":
        size = sys.argv[sys.argv.index("--size") + 1]
        return latency_inprocess(size, sys.argv[sys.argv.index("--") + 1:])
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["build", "attn", "eval", "latency", "ort", "mapgate"])
    p.add_argument("--config", choices=list(CONFIGS), required=True)
    p.add_argument("--size", choices=list(SIZES), required=True)
    p.add_argument("--index", type=int, default=1, choices=[1, 2, 3], help="build for eval and latency")
    p.add_argument("--builds", type=int, help="D5c configurations: number of builds (default 1)")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    {"build": build, "attn": attn, "eval": evaluate, "latency": latency, "ort": ort, "mapgate": mapgate}[args.step](args)


if __name__ == "__main__":
    main()
