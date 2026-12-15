# Measurement protocol

Written in D0, updated at the D0 closing step with the project owner's decisions. Any later change must be approved
by the project owner and noted in the phase report.

## Input and batch

- Input is 640×640 RGB.
- Batch size is 1. Phase D6 also uses batch 4 and 8.

## Accuracy

- COCO val2017, all 5000 images, scored with `pycocotools`.
- Metrics: mAP50-95, mAP50, AP small, AP medium, AP large.
- Every precision uses the same pre-processing and post-processing. Only the engine changes.

## Calibration

- Calibration images come from train2017 only, drawn with a fixed seed. The file list is saved.
- INT8 calibration methods: `entropy` and `max` only. The grid is 2 methods × 128, 300, 500 and 1000 images.
- A script that gets any other method name, `percentile` included, stops with an error. ModelOpt's Python API would
  silently run `max` instead, so names go through `check_calib_method` in `scripts/common.py` first.

## FP32 and TF32

- The TensorRT FP32 step is two separate runs, each with its own engine: **strict FP32** (`BuilderFlag.TF32` off) and
  **default** (`BuilderFlag.TF32` on). The `tf32` field says which one a row is.
- PyTorch has separate TF32 switches for convolutions and matrix products, so its rows leave `tf32` empty and record
  the settings in `note`.
- The D0 PyTorch runs used PyTorch's defaults: `torch.backends.cudnn.allow_tf32=True`,
  `torch.backends.cuda.matmul.allow_tf32=False`, float32 matmul precision `highest`. Convolutions could therefore use
  TF32 and matrix products could not.

## Latency

- At least 1000 timed inferences after warm-up.
- Timing is CUDA-synchronized.
- Report the median and p95.
- Model-only and end-to-end latency are measured and reported separately.
- **Model-only:** the input tensor is already on the GPU. Time covers the model or engine call.
- **End-to-end:** from the decoded image in RAM to the final result on the CPU. It covers pre-processing, upload, the
  model or engine call, post-processing and the copy of the results to the CPU. JPEG decoding is not included.
- GPU clock, temperature and power (NVML) are recorded at the start and end of every repeat.
- Every measurement is repeated 3 times.
- Nothing else runs on the GPU during a measurement.

## GPU memory

Method: the `cudaMemGetInfo` difference. `gpu_mem_method` is `cudaMemGetInfo_delta`.

1. **First reading:** in a new process, after the CUDA context exists and the input tensors are on the GPU, right before
   the model or engine is loaded.
2. **Second reading:** right after the last timed model-only inference of the repeat, with the model or engine still
   loaded.

`gpu_mem_mb` is the increase in used memory between the two, in MiB. It includes weights, activations and, for PyTorch,
the allocator's cache. It leaves out the CUDA context and the input tensors. In PyTorch, repeats after the first can be
higher, because the cache also holds memory from the end-to-end runs before them.

## Engines

- The engine is rebuilt for every configuration, and the versions that built it are recorded.
- Every TensorRT engine has a layer dump in `results/layers/<run_id>.json`, and its results row has a
  `layer_precision_summary`.

## Results schema

Results are JSONL files in `results/`, one line per run. A field that was not measured stays empty (`null`).
Bad runs are kept, with `status` set to `invalid` and the reason in `note`.

| Field | Meaning |
|---|---|
| `run_id` | unique run name |
| `experiment` | phase or experiment, e.g. `D0` |
| `model` | model name |
| `precision` | e.g. `fp32`, `fp16`, `int8`, `mixed` |
| `tf32` | `on` or `off`, the TF32 flag a TensorRT engine was built with |
| `quant_method`, `calib_method`, `calib_images` | quantization settings |
| `batch` | inference batch size of a latency and memory run |
| `eval_batch` | batch size of an accuracy run |
| `map50_95`, `map50`, `ap_small`, `ap_medium`, `ap_large` | COCO metrics, 0–1 |
| `lat_model_median_ms`, `lat_model_p95_ms` | model-only latency |
| `lat_e2e_median_ms`, `lat_e2e_p95_ms` | end-to-end latency |
| `throughput` | images per second |
| `gpu_mem_mb`, `gpu_mem_method` | GPU memory and how it was measured |
| `engine_size_mb`, `build_time_s` | engine file size and build time |
| `layer_precision_summary` | layers per precision |
| `env` | `wsl2` or `windows` |
| `gpu`, `driver`, `cuda` | hardware, driver and CUDA version |
| `tensorrt`, `torch`, `onnx_opset`, `modelopt`, `python` | software versions |
| `repo_commit`, `dfine_commit` | source commits |
| `date` | run time, ISO 8601 |
| `status` | `valid` or `invalid` |
| `note` | free text |

## `repo_commit` of early runs

16 Aralık 2026 öncesi koşuların repo_commit değerleri, .git-archive-20261216 içindeki eski geçmişe aittir.

The same is true of the D0 runs made on 16 December 2026 before the history was restarted, up to and including
`D0_dfine-m_fp32_torch-latency_20261216-001758_r3`. The archive is local and not committed.
