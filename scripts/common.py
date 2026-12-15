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
    "run_id", "experiment", "model", "precision", "quant_method", "calib_method", "calib_images",
    "batch", "map50_95", "map50", "ap_small", "ap_medium", "ap_large",
    "lat_model_median_ms", "lat_model_p95_ms", "lat_e2e_median_ms", "lat_e2e_p95_ms",
    "throughput", "gpu_mem_mb", "gpu_mem_method", "engine_size_mb", "build_time_s",
    "layer_precision_summary", "env", "gpu", "driver", "cuda", "tensorrt", "torch", "onnx_opset",
    "modelopt", "python", "repo_commit", "dfine_commit", "date", "status", "note",
]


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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps({k: row.get(k) for k in FIELDS}) + "\n")


def gpu_state():
    """Device-wide utilization and memory. WSL2 does not list other processes, so this is the idle check."""
    out = run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"])
    if not out:
        return None
    util, mem = [s.strip() for s in out.splitlines()[0].split(",")]
    return {"util_pct": util, "mem_used_mib": mem}
