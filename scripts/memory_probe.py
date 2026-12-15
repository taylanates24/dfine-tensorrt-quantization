"""Compare GPU memory methods. Writes results/memory_methods_<experiment>_<time>.json.

Stages run in one process: idle, CUDA context, a known 1000 MiB torch allocation, a known 1000 MiB
allocation made directly with the CUDA driver (as TensorRT does, outside torch), model, inference.
NVML is read immediately and again after a wait, because its first reading can lag.
The last stage samples the device-wide counters while this process allocates nothing.
"""

import argparse
import ctypes
import json
import os
import time

import pynvml as nv
import torch

from common import RESULTS_DIR, now, run
from pipeline import add_backend_args, make_backend

MIB = 2**20


def nvml_used(handle):
    v2 = nv.nvmlDeviceGetMemoryInfo(handle, version=nv.nvmlMemory_v2)
    return {
        "v1_used_mib": nv.nvmlDeviceGetMemoryInfo(handle).used / MIB,
        "v2_used_mib": v2.used / MIB,
        "v2_reserved_mib": v2.reserved / MIB,
    }


def nvml_process(handle):
    try:
        procs = nv.nvmlDeviceGetComputeRunningProcesses(handle)
    except nv.NVMLError as e:
        return f"error: {e}"
    mine = [p for p in procs if p.pid == os.getpid()]
    return mine[0].usedGpuMemory if mine else f"own pid not listed ({len(procs)} processes listed)"


def main():
    p = argparse.ArgumentParser()
    add_backend_args(p)
    p.add_argument("--wait", type=float, default=2.0, help="seconds before the second NVML reading")
    args = p.parse_args()

    nv.nvmlInit()
    h = nv.nvmlDeviceGetHandleByIndex(0)
    stages = []

    def snap(name, cuda=True):
        s = {"stage": name, "nvml_immediate": nvml_used(h)}
        time.sleep(args.wait)
        s |= {
            "nvml_after_wait": nvml_used(h),
            "nvml_process": nvml_process(h),
            "nvidia_smi_used_mib": run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
            ),
        }
        if cuda:
            torch.cuda.synchronize()
            free, total = torch.cuda.mem_get_info()
            s |= {
                "cuda_mem_get_info_used_mib": (total - free) / MIB,
                "torch_allocated_mib": torch.cuda.memory_allocated() / MIB,
                "torch_max_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
                "torch_reserved_mib": torch.cuda.memory_reserved() / MIB,
            }
        stages.append(s)
        print(s, flush=True)

    snap("before_cuda", cuda=False)
    torch.zeros(1, device="cuda")
    snap("cuda_context")
    block = torch.empty(1000 * MIB, dtype=torch.uint8, device="cuda")
    snap("known_1000mib")
    del block
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    snap("released")
    cuda = ctypes.CDLL("libcuda.so.1")
    ptr = ctypes.c_uint64()
    if cuda.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(1000 * MIB)):
        raise SystemExit("cuMemAlloc failed")
    snap("known_1000mib_outside_torch")
    cuda.cuMemFree_v2(ptr)
    snap("released_outside_torch")
    backend = make_backend(args)
    snap("model_loaded")
    x = torch.rand(1, 3, 640, 640, device="cuda")
    for _ in range(20):
        backend(x)
    snap("after_inference")
    torch.cuda.empty_cache()
    snap("after_empty_cache")

    drift = []
    for _ in range(30):
        free, total = torch.cuda.mem_get_info()
        drift.append({"cuda_used_mib": (total - free) / MIB, **nvml_used(h)})
        time.sleep(1)

    t = now()
    out = RESULTS_DIR / f"memory_methods_{args.experiment}_{t:%Y%m%d-%H%M%S}.json"
    data = {"date": t.isoformat(timespec="seconds"), "stages": stages, "idle_samples_1s": drift}
    out.write_text(json.dumps(data, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
