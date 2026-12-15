# Measurement protocol

Written in D0. Any later change must be approved by the project owner and noted in the phase report.

## Input and batch

- Input is 640×640 RGB.
- Batch size is 1. Phase D6 also uses batch 4 and 8.

## Accuracy

- COCO val2017, all 5000 images, scored with `pycocotools`.
- Metrics: mAP50-95, mAP50, AP small, AP medium, AP large.
- Every precision uses the same pre-processing and post-processing. Only the engine changes.

## Calibration

- Calibration images come from train2017 only, drawn with a fixed seed. The file list is saved.
- Set sizes: 128, 300, 500 and 1000 images.

## Latency

- At least 1000 timed inferences after warm-up.
- Timing is CUDA-synchronized.
- Report the median and p95.
- Model-only and end-to-end latency are measured and reported separately.
- Every measurement is repeated 3 times.
- Nothing else runs on the GPU during a measurement.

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
| `quant_method`, `calib_method`, `calib_images` | quantization settings |
| `batch` | batch size |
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

## Open points

Not fixed yet. The project owner decides.

- GPU memory method: see `docs/memory_method.md`.
