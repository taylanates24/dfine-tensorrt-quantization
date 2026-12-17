"""Shared paths, results schema and environment info."""

import json
import os
import platform
import subprocess
from datetime import datetime
from importlib import metadata
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
DFINE_DIR = ROOT / "third_party" / "D-FINE"
COCO_DIR = ROOT / "data" / "coco"
RESULTS_DIR = ROOT / "results"
LAYERS_DIR = RESULTS_DIR / "layers"

# Schema documented in docs/protocol.md. Unmeasured fields stay null.
FIELDS = [
    "run_id", "experiment", "model", "precision", "tf32", "quant_method", "calib_method",
    "calib_images", "clock_mode", "lock_gr_mhz", "lock_mem_mhz",
    "batch", "eval_batch", "map50_95", "map50", "ap_small", "ap_medium", "ap_large",
    "lat_model_median_ms", "lat_model_p95_ms", "lat_e2e_median_ms", "lat_e2e_p95_ms",
    "lat_model_graph_median_ms", "lat_model_graph_p95_ms",
    "throughput", "gpu_mem_mb", "gpu_mem_method", "engine_size_mb", "build_time_s",
    "layer_precision_summary", "env", "gpu", "driver", "cuda", "tensorrt", "torch", "onnx_opset",
    "modelopt", "python", "repo_commit", "dfine_commit", "date", "status", "note",
]

# INT8 calibration methods of the protocol. ModelOpt's Python API runs max for any name it does not
# know, so every script that takes a method name must pass it through check_calib_method first.
CALIB_METHODS = ("entropy", "max")


def check_calib_method(name):
    if name not in CALIB_METHODS:
        raise ValueError(f"unsupported calibration method {name!r}, use one of {CALIB_METHODS}")
    return name


def reported_memory(row):
    """gpu_mem_mb if it is the value the protocol reports, the one from repeat 1. None for later repeats."""
    return row.get("gpu_mem_mb") if row["run_id"].endswith("_r1") else None


def run(cmd, cwd=None):
    """Return stdout of cmd, or None if it fails."""
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if p.returncode != 0:
        return None
    return p.stdout.decode("utf-8", "replace").replace("\x00", "").strip()


def pkg_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def now():
    return datetime.now(ZoneInfo("Europe/Istanbul"))


def make_run_id(experiment, model, precision, kind):
    return f"{experiment}_{model}_{precision}_{kind}_{now():%Y%m%d-%H%M%S}"


def repo_commit():
    """HEAD hash, with '-dirty' when anything outside results/ differs from it."""
    head = run(["git", "rev-parse", "HEAD"], ROOT)
    return f"{head}-dirty" if run(["git", "status", "--porcelain", "--", ".", ":!results"], ROOT) else head


def base_row():
    """Row with every schema field, software and hardware fields filled in."""
    import torch

    row = dict.fromkeys(FIELDS)
    smi = run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    gpu, driver = [s.strip() for s in smi.splitlines()[0].split(",")] if smi else (None, None)
    row.update(
        env="windows" if os.name == "nt" else "wsl2",
        gpu=gpu,
        driver=driver,
        cuda=torch.version.cuda,
        tensorrt=pkg_version("tensorrt"),
        torch=torch.__version__,
        modelopt=pkg_version("nvidia-modelopt"),
        python=platform.python_version(),
        repo_commit=repo_commit(),
        dfine_commit=run(["git", "rev-parse", "HEAD"], DFINE_DIR),
        date=now().isoformat(timespec="seconds"),
        status="valid",
    )
    return row


def append_result(row, path):
    unknown = set(row) - set(FIELDS)
    if unknown:
        raise ValueError(f"fields not in schema: {sorted(unknown)}")
    if row.get("calib_method") is not None:
        check_calib_method(row["calib_method"])
    if row.get("tf32") not in (None, "on", "off"):
        raise ValueError(f"tf32 must be on, off or empty, not {row['tf32']!r}")
    if row.get("clock_mode") not in (None, "default", "locked"):
        raise ValueError(f"clock_mode must be default, locked or empty, not {row['clock_mode']!r}")
    if row.get("lat_model_median_ms") is not None and row.get("clock_mode") is None:
        raise ValueError("a latency row needs clock_mode")
    if (row.get("clock_mode") == "locked") != (row.get("lock_gr_mhz") is not None):
        raise ValueError("lock_gr_mhz goes with clock_mode locked, and only with it")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps({k: row.get(k) for k in FIELDS}, ensure_ascii=False) + "\n")


def torch_tf32_settings():
    """PyTorch's TF32 switches, for the note of PyTorch rows."""
    import torch

    return (
        f"cudnn.allow_tf32={torch.backends.cudnn.allow_tf32}, "
        f"cuda.matmul.allow_tf32={torch.backends.cuda.matmul.allow_tf32}, "
        f"float32_matmul_precision={torch.get_float32_matmul_precision()}"
    )


def nvml_state():
    """GPU clock, temperature and power right now."""
    import pynvml as nv

    nv.nvmlInit()
    h = nv.nvmlDeviceGetHandleByIndex(0)
    state = {
        "gr_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_GRAPHICS),
        "sm_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
        "mem_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM),
        "temp_c": nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
        "power_w": nv.nvmlDeviceGetPowerUsage(h) / 1000,
    }
    nv.nvmlShutdown()
    return state


def gpu_state():
    """Device-wide utilization and memory. WSL2 does not list other processes, so this is the idle check."""
    out = run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"])
    if not out:
        return None
    util, mem = [s.strip() for s in out.splitlines()[0].split(",")]
    return {"util_pct": util, "mem_used_mib": mem}
