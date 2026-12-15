# GPU memory measurement on WSL2

Tested in D0 on WSL2 with driver 621.47. **No method is fixed yet. The project owner decides.**

Data: `results/memory_methods_D0_20261216-000837.json`, written by `scripts/memory_probe.py`. The table comes from `scripts/memory_table.py`.

| Stage (MiB) | NVML used, immediate | NVML used, after wait | nvidia-smi | cudaMemGetInfo used | torch allocated | torch max allocated | torch reserved |
|---|---:|---:|---:|---:|---:|---:|---:|
| `before_cuda` | 4.7 | 4.7 | 5.0 |  |  |  |  |
| `cuda_context` | 244.0 | 244.0 | 244.0 | 1333.5 | 0.0 | 0.0 | 2.0 |
| `known_1000mib` | 500.0 | 1244.0 | 1244.0 | 2333.5 | 1000.0 | 1000.0 | 1002.0 |
| `released` | 242.0 | 242.0 | 242.0 | 1331.5 | 0.0 | 0.0 | 0.0 |
| `known_1000mib_outside_torch` | 498.0 | 1242.0 | 1242.0 | 2331.5 | 0.0 | 0.0 | 0.0 |
| `released_outside_torch` | 242.0 | 242.0 | 242.0 | 1331.5 | 0.0 | 0.0 | 0.0 |
| `model_loaded` | 318.0 | 318.0 | 318.0 | 1407.5 | 74.1 | 74.1 | 76.0 |
| `after_inference` | 494.0 | 494.0 | 494.0 | 1583.5 | 78.8 | 171.4 | 200.0 |
| `after_empty_cache` | 390.0 | 390.0 | 390.0 | 1479.5 | 78.8 | 171.4 | 96.0 |

| Idle counter, 30 samples 1 s apart | Min | Max |
|---|---:|---:|
| `cuda_used_mib` | 1479.5 | 1479.5 |
| `v1_used_mib` | 718.0 | 718.0 |
| `v2_used_mib` | 390.0 | 390.0 |
| `v2_reserved_mib` | 328.0 | 328.0 |

The two `known_1000mib` stages each hold a 1000 MiB allocation, the first made by torch and the second made
directly through the CUDA driver. A method works if it goes up by about 1000 MiB in both.

## What each method measures

| Method | Measures | Works on WSL2? |
|---|---|---|
| `torch.cuda.memory_allocated` / `max_memory_allocated` | Tensors held by torch's allocator, now or at peak | Yes, but it misses every allocation made outside torch, including TensorRT's |
| `torch.cuda.memory_reserved` | Memory torch's allocator has taken from the driver, including its cache | Yes, with the same limit |
| `cudaMemGetInfo` (`torch.cuda.mem_get_info`), difference | Device-wide used memory, from any allocator | Yes. Both known allocations read exactly 1000 MiB |
| NVML `nvmlDeviceGetMemoryInfo`, difference | Device-wide used memory | Yes, after a wait. Right after an allocation it reads too low |
| `nvidia-smi --query-gpu=memory.used` | Same counter as NVML | Yes, with the same delay, in whole MiB |
| NVML per-process memory | Memory of one process | No. The process is listed, but its memory value is empty |
| `nvidia-smi` process list | Memory of each process | No. The list is empty |

The NVML v1 call also counts memory reserved by the driver, 328 MiB here. The v2 call reports it separately.
`cudaMemGetInfo` starts from a higher base than NVML. We did not find out what the extra memory is. The base stayed
constant, so differences are not affected.

## Recommendation

Use the **`cudaMemGetInfo` difference**:

1. Start a new process and create the CUDA context. Read the used memory.
2. Load the model or engine, run the warm-up and the timed inferences at the target batch size, then read it again.
3. Report the difference as `gpu_mem_mb`, with `gpu_mem_method` set to `cuda_mem_get_info_delta`.

Why:

- It counts torch and TensorRT memory the same way, so FP32, FP16 and INT8 can be compared.
- It was exact for both known allocations, with no delay.

Limits:

- It is device-wide. Anything else that allocates on the GPU during the run ends up in the number, so nothing else
  may run. In the idle test the counter did not move.
- For PyTorch it includes the allocator's cache, so it is higher than `max_memory_allocated`. Recording that value
  in `note` for PyTorch runs would show the difference.
- It is a reading at one point in time, not a peak. A TensorRT context allocates its activation memory when it is
  created, so this matters less there. That is an inference from the documentation and has to be checked in D1.
- The CUDA context itself is not included.
