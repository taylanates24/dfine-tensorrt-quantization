"""Build TensorRT engines from an ONNX model. Each build gets a build row, a layer dump and a sidecar file.

TensorRT does not build the same engine twice, so the protocol asks for 3 builds of every configuration. They are
independent, with a new builder each time, and are numbered b1 to b3 in run_id and build_index in the sidecar.

TensorRT 11 networks are always strongly typed, so the precision comes from the ONNX model. BuilderFlag.TF32 is
on by default and is cleared for --tf32 off. All other builder settings keep their defaults and are recorded.

Clock: TensorRT picks kernels by timing them, so an engine whose latency is reported must be built at the locked clock.
Before each build a separate process checks under load whether the core clock is held at --lock-mhz, and the result goes
to clock_mode of the build row. --clock-mode default allows an unlocked build, which is for accuracy runs only.

The sidecar engines/<run_id>.json lets eval_coco.py and latency.py copy the build facts into their rows, calib_method
included. --calib-method is required for INT8 engines and refused for others.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import onnx
import tensorrt as trt

from common import RESULTS_DIR, ROOT, append_result, base_row, check_calib_method, gpu_state, make_run_id, nvml_state
from layer_precision import dump


LOCK_MHZ = 2505  # docs/protocol.md


def clock_state(mhz):
    """"locked" or "default", and the evidence. Runs check_lock in its own process, so the build process stays clean."""
    code = f"import json; from gpu_clock import check_lock; print(json.dumps(check_lock({mhz})))"
    p = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parent, capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"clock check failed: {p.stderr}")
    locked, evidence = json.loads(p.stdout.splitlines()[-1])
    return ("locked" if locked else "default"), {k: v for k, v in evidence.items() if k != "limits"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("onnx")
    p.add_argument("--experiment", required=True)
    p.add_argument("--model", default="dfine-m")
    p.add_argument("--precision", required=True)
    p.add_argument("--tf32", choices=["on", "off"], required=True)
    p.add_argument("--variant", default="", help="extra run_id part, e.g. autocast-random")
    p.add_argument("--builds", type=int, default=3)
    p.add_argument("--quant-method", default=None)
    p.add_argument("--calib-images", type=int, default=None)
    p.add_argument("--calib-method", type=check_calib_method, default=None, help="INT8 calibration method of the ONNX model")
    p.add_argument("--profile-iters", type=int, default=0, help="also record per-layer times")
    p.add_argument("--clock-mode", choices=["locked", "default"], default="locked",
                   help="locked stops if the clock is not held, default allows an unlocked build for accuracy runs")
    p.add_argument("--lock-mhz", type=int, default=LOCK_MHZ)
    p.add_argument("--note", default="")
    args = p.parse_args()
    if (args.precision == "int8") != (args.calib_method is not None):
        raise SystemExit("--calib-method is required for --precision int8, and only for it")
    for index in range(1, args.builds + 1):
        build(args, index)


def build(args, index):
    for _ in range(30):  # the load of a previous build stays in the utilization value for a moment
        idle = gpu_state()
        if not idle or int(idle["util_pct"]) <= 10:
            break
        time.sleep(1)
    print("GPU before build:", idle)
    if idle and int(idle["util_pct"]) > 10:
        raise SystemExit("GPU is busy, kernel timings during the build would be wrong")
    # Callers that build their own args (D2) may not pass a clock mode. The state is then only recorded.
    mhz = getattr(args, "lock_mhz", LOCK_MHZ)
    clock_mode, evidence = clock_state(mhz)
    print("clock during the build:", clock_mode, evidence)
    if getattr(args, "clock_mode", None) == "locked" and clock_mode != "locked":
        raise SystemExit("GPU clock is not locked at the expected value, nothing was built")

    logger = trt.Logger(trt.Logger.WARNING)
    data = open(args.onnx, "rb").read()
    opset = next(o.version for o in onnx.load_from_string(data).opset_import if o.domain in ("", "ai.onnx"))

    t0 = time.perf_counter()
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(data):
        raise SystemExit("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    (config.set_flag if args.tf32 == "on" else config.clear_flag)(trt.BuilderFlag.TF32)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    settings = {
        "tf32_flag": config.get_flag(trt.BuilderFlag.TF32),
        "optimization_level": config.builder_optimization_level,
        "profiling_verbosity": "DETAILED",
        "strongly_typed": network.get_flag(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED),
    }
    t1 = time.perf_counter()
    plan = builder.build_serialized_network(network, config)
    build_s = time.perf_counter() - t1
    if plan is None:
        raise SystemExit("build failed")
    after = nvml_state()
    if clock_mode == "locked" and abs(after["gr_mhz"] - mhz) > 15:
        clock_mode = "default"  # the lock was lost during the build
    blob = bytes(plan)

    tag = f"tf32-{args.tf32}" + (f"-{args.variant}" if args.variant else "") + f"-b{index}"
    run_id = make_run_id(args.experiment, args.model, args.precision, f"{tag}_trt-build")
    path = ROOT / "engines" / f"{run_id}.engine"
    path.write_bytes(blob)
    engine = trt.Runtime(logger).deserialize_cuda_engine(blob)
    summary = dump(engine, run_id, args.profile_iters)

    row = base_row()
    row.update(
        run_id=run_id, experiment=args.experiment, model=args.model, precision=args.precision, tf32=args.tf32,
        clock_mode=clock_mode, lock_gr_mhz=mhz if clock_mode == "locked" else None,
        quant_method=args.quant_method, calib_method=getattr(args, "calib_method", None), calib_images=args.calib_images,
        engine_size_mb=len(blob) / 2**20, build_time_s=build_s, layer_precision_summary=summary, onnx_opset=opset,
        note=(
            f"engine build {index} of {args.builds}, {settings}, network layers {network.num_layers}, parse {t1 - t0:.2f} s (not in "
            f"build_time_s), onnx {args.onnx} sha256 {hashlib.sha256(data).hexdigest()}. "
            f"Clock check before the build {evidence}, clock after the build {after}. {args.note}"
        ).strip(),
    )
    append_result(row, RESULTS_DIR / f"{args.experiment}.jsonl")
    keep = ("precision", "tf32", "quant_method", "calib_method", "calib_images", "engine_size_mb", "build_time_s",
            "layer_precision_summary", "onnx_opset")
    path.with_suffix(".json").write_text(json.dumps(
        {"build_run_id": run_id, "tag": tag, "build_index": index, "clock_mode": clock_mode, **{k: row[k] for k in keep}}, indent=1) + "\n")
    print(path, f"{row['engine_size_mb']:.1f} MiB, {build_s:.1f} s")


if __name__ == "__main__":
    main()
