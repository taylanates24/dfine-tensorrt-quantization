"""Write the environment inventory to results/env_<experiment>.json."""

import argparse
import json
import platform
from pathlib import Path

from common import RESULTS_DIR, now, pkg_version, run

PACKAGES = [
    "torch", "torchvision", "tensorrt", "tensorrt-cu13-libs", "tensorrt-cu13-bindings",
    "nvidia-modelopt", "onnx", "onnxruntime-gpu", "cupy-cuda13x", "numpy", "pycocotools",
    "faster-coco-eval", "transformers", "nvidia-ml-py",
]


def nvml_probe():
    """Call each NVML query the project may need and record its value or its error."""
    import pynvml as nv

    nv.nvmlInit()
    h = nv.nvmlDeviceGetHandleByIndex(0)
    calls = {
        "driver_version": nv.nvmlSystemGetDriverVersion,
        "cuda_driver_version": nv.nvmlSystemGetCudaDriverVersion,
        "name": lambda: nv.nvmlDeviceGetName(h),
        "memory_total_used_mib": lambda: [
            round(getattr(nv.nvmlDeviceGetMemoryInfo(h), k) / 2**20) for k in ("total", "used")
        ],
        "utilization_gpu_pct": lambda: nv.nvmlDeviceGetUtilizationRates(h).gpu,
        "temperature_c": lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
        "power_mw": lambda: nv.nvmlDeviceGetPowerUsage(h),
        "power_limit_mw": lambda: nv.nvmlDeviceGetEnforcedPowerLimit(h),
        "clock_sm_mhz": lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
        "performance_state": lambda: nv.nvmlDeviceGetPerformanceState(h),
        "throttle_reasons": lambda: nv.nvmlDeviceGetCurrentClocksThrottleReasons(h),
        "compute_processes": lambda: [
            [p.pid, p.usedGpuMemory] for p in nv.nvmlDeviceGetComputeRunningProcesses(h)
        ],
    }
    out = {}
    for name, fn in calls.items():
        try:
            out[name] = fn()
        except nv.NVMLError as e:
            out[name] = f"error: {e}"
    nv.nvmlShutdown()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True)
    p.add_argument("--conda", default=str(Path.home() / "miniforge3/bin/conda"))
    args = p.parse_args()

    import torch

    os_release = dict(
        line.split("=", 1) for line in Path("/etc/os-release").read_text().splitlines() if "=" in line
    )
    smi_q = run(["nvidia-smi", "-q"]) or ""
    fields = [line.split(" : ", 1) for line in smi_q.splitlines() if " : " in line]
    cuda_ok = torch.cuda.is_available()
    info = {
        "date": now().isoformat(timespec="seconds"),
        "os": os_release.get("PRETTY_NAME", "").strip('"'),
        "kernel": platform.release(),
        "wsl_version": run(["wslinfo", "--wsl-version"]),
        "windows_version": run(["/mnt/c/Windows/System32/cmd.exe", "/c", "ver"]),
        "cpu": run(["sh", "-c", "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"]),
        "ram_total_kb": run(["sh", "-c", "grep MemTotal /proc/meminfo | tr -dc 0-9"]),
        "conda_version": run([args.conda, "--version"]),
        "system_nvcc": run(["sh", "-c", "nvcc --version | tail -1"]),
        "nvidia_smi": run(["nvidia-smi"]),
        "nvidia_smi_q_na_fields": sorted({k.strip() for k, v in fields if v.strip() == "N/A"}),
        "nvidia_smi_compute_apps": run(
            ["nvidia-smi", "--query-compute-apps=pid,name,used_memory", "--format=csv"]
        ),
        "nvml": nvml_probe(),
        "torch_cuda_available": cuda_ok,
        "torch_cuda_version": torch.version.cuda,
        "torch_cudnn_version": torch.backends.cudnn.version() if cuda_ok else None,
        "gpu": torch.cuda.get_device_name(0) if cuda_ok else None,
        "packages": {n: pkg_version(n) for n in PACKAGES},
        "python": platform.python_version(),
    }
    path = RESULTS_DIR / f"env_{args.experiment}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
