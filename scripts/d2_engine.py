"""Build, evaluate and compare the D2 INT8 engines with the shared scripts, unchanged.

  build    one engine build (--index 1 to 3) with build_trt.py and the builder settings of the D1 FP16 engine
  eval     full val2017 mAP of build 1 with eval_coco.py. --index 2 and 3 only for a phase's final configurations
  compare  build 1 against the D1 FP16 engine on fixed-seed val2017 images with compare_outputs.py

  latency  protocol latency of one build with latency.py, clock locked at 2505 MHz unless --clock-mode default is given
           refuses engines that were not built at the locked clock
  latency-commands  print the latency command of every valid build made at the locked clock, run nothing

The shared scripts cannot record calib_method: build_trt.py has no argument for it, and eval_coco.py and latency.py do
not copy it from the sidecar. This wrapper fills the field on the way to results/D2.jsonl and adds it to the sidecar.
"""

import argparse
import json
import sys
from pathlib import Path

from common import RESULTS_DIR, ROOT, check_calib_method

EXPERIMENT = "D2"
LOCK_MHZ = 2505
REFERENCE = "engines/D1_dfine-m_fp16_tf32-on-autocast_trt-build_20261216-084515.engine"


def variant(args):
    return getattr(args, "tag", None) or f"{args.method}-n{args.images}"


def onnx_path(args):
    return f"engines/D2_onnx/dfine-m_int8_{variant(args)}.onnx"


def rows():
    path = RESULTS_DIR / f"{EXPERIMENT}.jsonl"
    return [json.loads(line) for line in open(path)] if path.exists() else []


def find_engine(args, index=1, locked_only=False):
    """Newest valid build of this configuration and index. Latency may only use builds made at the locked clock."""
    key = f"tf32-on-{variant(args)}-b{index}_trt-build_"
    ids = [r["run_id"] for r in rows() if key in r["run_id"] and r["status"] == "valid"
           and (r["clock_mode"] == "locked" or not locked_only)]
    if not ids:
        raise SystemExit(f"no valid build {index} of {variant(args)}" + (" made at the locked clock" if locked_only else ""))
    return Path("engines") / f"{ids[-1]}.engine"


def with_calib_method(module, method, seen=None):
    """Make module.append_result fill calib_method."""
    write = module.append_result

    def append(row, path):
        row["calib_method"] = method  # None for FP16
        if seen is not None:
            seen.append(row["run_id"])
        write(row, path)

    module.append_result = append


def build(args):
    """build_trt.py tests the clock lock before the build and reads the clock after it. It stops if there is no lock."""
    import build_trt

    quant = json.loads((RESULTS_DIR / f"{EXPERIMENT}_quantize_{variant(args)}.json").read_text())
    seen = []
    with_calib_method(build_trt, args.method, seen)
    build_trt.build(argparse.Namespace(
        onnx=onnx_path(args), experiment=EXPERIMENT, model="dfine-m", precision="int8", tf32="on", variant=variant(args),
        builds=3, quant_method="modelopt-onnx-ptq", calib_images=args.images, profile_iters=0,
        clock_mode="locked", lock_mhz=LOCK_MHZ,
        note=f"quantization record results/{EXPERIMENT}_quantize_{variant(args)}.json, its output sha256 {quant['output_sha256']}.",
    ), args.index)
    sidecar = ROOT / "engines" / f"{seen[0]}.json"
    sidecar.write_text(json.dumps(json.loads(sidecar.read_text()) | {"calib_method": args.method}, indent=1) + "\n")


def evaluate(args):
    import eval_coco

    with_calib_method(eval_coco, args.method)
    sys.argv = ["eval_coco.py", "--backend", "tensorrt", "--engine", str(find_engine(args, args.index)), "--experiment", EXPERIMENT,
                "--precision", "int8", "--tf32", "on", *(["--final"] if args.index > 1 else [])]
    eval_coco.main()


def compare(args):
    import compare_outputs

    compare_outputs.RESULTS_DIR = RESULTS_DIR / f"{EXPERIMENT}_compare"
    compare_outputs.RESULTS_DIR.mkdir(exist_ok=True)
    side_a, name = (f"trt:{REFERENCE}", "fp16-autocast") if args.reference == "fp16" else (f"ort:{onnx_path(args)}", "onnxruntime")
    sys.argv = ["compare_outputs.py", "--a", side_a, "--b", f"trt:{find_engine(args)}",
                "--name", f"{EXPERIMENT}_int8-{variant(args)}_vs_{name}", "--images", "100", "--seed", "0"]
    compare_outputs.main()


def latency(args):
    import latency as shared

    with_calib_method(shared, args.method)
    sys.argv = ["latency.py", "--backend", "tensorrt", "--engine", str(find_engine(args, args.index, locked_only=True)), "--experiment", EXPERIMENT,
                "--precision", "int8", "--tf32", "on", "--clock-mode", args.clock_mode]
    if args.clock_mode == "locked":
        sys.argv += ["--lock-mhz", "2505"]
    if args.dry_run:
        return print(" ".join(sys.argv))
    shared.main()


def latency_commands():
    for r in rows():
        if "_trt-build_" in r["run_id"] and r["status"] == "valid" and r["clock_mode"] == "locked":
            index = r["run_id"].split("_trt-build_")[0][-1]
            print(f"scripts/gpu_run.sh python scripts/d2_engine.py latency --method {r['calib_method']} "
                  f"--images {r['calib_images']} --index {index}")


def main():
    global EXPERIMENT
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["build", "eval", "compare", "latency", "latency-commands"])
    p.add_argument("--method", type=check_calib_method)
    p.add_argument("--images", type=int, choices=[128, 300, 500, 1000])
    p.add_argument("--index", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--clock-mode", choices=["locked", "default"], default="locked")
    p.add_argument("--experiment", choices=["D2", "D2_teshis", "D2_kademeli"], default="D2",
                   help="D2 is the method and image grid, D2_teshis the diagnosis, D2_kademeli the block by block steps")
    p.add_argument("--tag", help="variant name, the --tag given to d2_quantize.py")
    p.add_argument("--reference", choices=["fp16", "ort"], default="fp16", help="compare only: side A is the D1 FP16 engine "
                   "or ONNX Runtime with the engine's own Q/DQ model")
    p.add_argument("--dry-run", action="store_true", help="latency only: print the latency.py call and stop")
    args = p.parse_args()
    if args.step == "latency-commands":
        return latency_commands()
    if args.method is None or args.images is None:
        p.error("--method and --images are required")
    if bool(args.tag) == (args.experiment == "D2"):
        p.error("--tag goes with the experiments other than D2, and only with them")
    EXPERIMENT = args.experiment
    {"build": build, "eval": evaluate, "compare": compare, "latency": latency}[args.step](args)


if __name__ == "__main__":
    main()
