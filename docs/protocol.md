# Measurement protocol

Written in D0, updated at the D0 closing step and in D1 with the project owner's decisions. Any later change must be
approved by the project owner and noted in the phase report.

D1 changes: the GPU clock section, the `clock_mode`, `lock_gr_mhz` and `lock_mem_mhz` fields, the per-inference and
GPU clock records, the first-repeat rule for GPU memory, the FP16 reference, the number of engine builds
and the clock lock for engine builds.

D1b changes: the measurement environment, the choice of WSL2 for speed measurements and the rules for reporting speed.

CUDA Graph change (2026-12-17): model-only latency with a CUDA Graph as an extra column of TensorRT latency runs, with
the `lat_model_graph_median_ms` and `lat_model_graph_p95_ms` fields.

## Measurement environment

- **Speed is measured on WSL2.** Publications state that the results were "measured on WSL2".
- D1b compared WSL2 with native Windows on the same GPU, at the same locked clock and with the same TensorRT version. For
  TensorRT model-only latency the medians differ by at most 1.3%, which is the size of the difference between builds
  (`results/D1b.jsonl`, `reports/D1b_2026-12-16.md`). PyTorch and end-to-end latency were higher on Windows.
- The Windows environment in `C:\dfine-trt-win` is kept until publication.
- These conditions of the machine are part of the setup and are not changed (`results/D1b_env.json`):
  - Windows power plan "Balanced" ("Dengeli").
  - Hardware-accelerated GPU scheduling is on for the RTX 4080.
  - The installed antivirus keeps running. Its service `rsEngineSvc` was seen using about one CPU core.
- **Windows version:** a Windows Update restart at 11:51 on 16 December 2026 changed it from 10.0.26200.9457 to
  10.0.26300.10251. The driver stayed at 621.47. D0 and the locked-clock runs of D1 were made on the old version. The
  default-clock runs of D1 and all D1b latency runs were made on the new one, so the comparison of locked and default
  clock in D1 also contains this change.

## Input and batch

- Input is 640×640 RGB.
- Batch size is 1. Phase D6 also uses batch 4 and 8.

## Accuracy

- COCO val2017, all 5000 images, scored with `pycocotools`.
- Metrics: mAP50-95, mAP50, AP small, AP medium, AP large.
- Every precision uses the same pre-processing and post-processing. Only the engine changes.
- Pre- and post-processing follow the val steps of each model's own source: `scripts/pipeline.py` for D-FINE-M,
  `scripts/yolo_pipeline.py` for YOLO26m.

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
- **Precisions are compared by the model-only median.** Next to p95, reports also give the share of inferences that take
  longer than 1.25 times the median of their repeat. D1b showed that this share can change between sessions for the same
  FP16 engine while the median stays nearly the same.
- **PyTorch latency is a reference only** and is always given with its range over the repeats or runs.
- **Model-only:** the input tensor is already on the GPU. Time covers the model or engine call.
- **Model-only with a CUDA Graph (TensorRT only):** an extra column next to model-only, which it does not replace;
  precisions are still compared by the plain model-only median. One CUDA Graph per input tensor is captured from
  `execute_async_v3` on the engine's stream after the end-to-end phase of repeat 1; each repeat then times the
  graph after its end-to-end phase. After the last repeat the outputs of the graph and of the plain call are compared
  byte by byte on every input, and the result is written in the row's note.
  The graphs stay loaded, so `gpu_mem_mb` of repeats 2 and 3 also holds their memory; repeat 1, the reported value, does not.
- **End-to-end:** from the decoded image in RAM to the final result on the CPU. It covers pre-processing, upload, the
  model or engine call, post-processing and the copy of the results to the CPU. JPEG decoding is not included.
- GPU clock, temperature and power (NVML) are recorded at the start and end of every repeat.
- Every measurement is repeated 3 times.
- Nothing else runs on the GPU during a measurement.
- Each repeat also writes two record files. They add information and do not change the measurement:
  - `results/timings/<run_id>.csv`: the time of every timed inference, model-only and end-to-end.
  - `results/timings/<run_id>_gpu.csv`: GPU clock, temperature and power every 100 ms (NVML), from a separate process.

## GPU clock

Every latency row has a `clock_mode`:

- **`locked`:** the main measurement. The GPU core clock is fixed at 2505 MHz, the official boost clock of the RTX 4080.
  The project owner sets the lock on Windows as administrator. It cannot be set from WSL. `lock_gr_mhz` and
  `lock_mem_mhz` hold the locked values. `lock_mem_mhz` is empty when the memory clock is not really locked.
- **`default`:** the driver chooses the clock. This is the reference for real use and is reported in its own table.

Before every repeat the script reads the clock limits NVML offers and the current clocks, and writes them to `note`. NVML has no call that returns
the applied lock. With `--clock-mode locked` the script therefore also runs a light and a heavy load first. Every clock
sample must be within 15 MHz of `--lock-mhz`, one step of the supported clock list. Otherwise the script stops and
measures nothing. After the run, the number of samples off the locked value goes to `note` too.

The D0 latency rows have no `clock_mode`. They were measured at the default clock.

## GPU memory

Method: the `cudaMemGetInfo` difference. `gpu_mem_method` is `cudaMemGetInfo_delta`.

1. **First reading:** in a new process, after the CUDA context exists and the input tensors are on the GPU, right before
   the model or engine is loaded.
2. **Second reading:** right after the last timed model-only inference of the repeat, with the model or engine still
   loaded.

`gpu_mem_mb` is the increase in used memory between the two, in MiB. It includes weights, activations and, for PyTorch,
the allocator's cache. It leaves out the CUDA context and the input tensors.

**The reported value is the one from repeat 1.** Repeats 2 and 3 can be higher, because torch's cache then also holds
memory from the end-to-end runs before them. Their values stay in the results file but are not used in tables.

## FP16 reference

From D2 on, "FP16" means one configuration: ModelOpt AutoCast with real images, the first 128 train2017 images of the
seed 0 list (`results/image_lists/train2017_seed0_n128.json`), made by `scripts/autocast_fp16.py --data real`. The
`autocast_random` variant belongs to D1 only and is not repeated.

## Engines

- The engine is rebuilt for every configuration, and the versions that built it are recorded.
- **From D2 on, every configuration gets 3 engine builds,** because TensorRT does not build the same engine twice. D1 used
  one build per configuration.
  - **Latency** is measured on all 3 builds, each with the full protocol (3 repeats). A build's value is the median of its
    repeats. Reports give the median of the 3 builds, with the smallest and largest build value.
  - **GPU memory** is repeat 1 of each build, summarized over the builds in the same way.
  - **mAP** is measured on the first build only. For the final configurations chosen at the end of a phase, it is measured
    on all 3 builds.
- **Every engine whose latency is reported is built at the locked clock.** TensorRT picks kernels by timing them during
  the build, so the clock can change the choice. The build row records the clock state during the build in `clock_mode`.
  An engine built without the lock is used only for accuracy (mAP). The rule was set after D1 was measured: of the D1
  engines, the four main ones follow it, and the two earlier FP32 builds do not.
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
| `clock_mode` | `locked` or `default`, the GPU clock setting of a latency run or an engine build |
| `lock_gr_mhz`, `lock_mem_mhz` | locked core and memory clock, empty if not locked |
| `batch` | inference batch size of a latency and memory run |
| `eval_batch` | batch size of an accuracy run |
| `map50_95`, `map50`, `ap_small`, `ap_medium`, `ap_large` | COCO metrics, 0–1 |
| `lat_model_median_ms`, `lat_model_p95_ms` | model-only latency |
| `lat_model_graph_median_ms`, `lat_model_graph_p95_ms` | model-only latency with a CUDA Graph, TensorRT only, an extra column |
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
