# dfine-tensorrt-quantization

What each TensorRT precision step costs and buys for real-time object detection on one desktop GPU: D-FINE-M and YOLO26m, from PyTorch FP32 to TensorRT FP32, FP16 and INT8, at 640x640 and 1920x1088, measured for latency and COCO accuracy. It also follows a 1920x1080 frame end to end, from a CPU pipeline to one CUDA Graph with several frames in flight.

## Results

<!-- RESULTS:START (scripts/release_tables.py) -->
| FP16 → INT8, batch 1 | mAP50-95 at 640x640 | Latency at 640x640 | Latency at 1920x1088 |
|---|---:|---:|---:|
| D-FINE-M | 0.5223 → 0.5199 | 1.79 → 1.44 ms (-19.3%) | 5.13 → 3.71 ms (-27.7%) |
| YOLO26m | 0.5248 → 0.5205 | 1.44 → 1.12 ms (-22.3%) | 4.92 → 3.36 ms (-31.7%) |

Latency is model-only with a CUDA Graph, the median over three engine builds at a locked clock.

End-to-end, D-FINE-M INT8 on 1920x1080 frames: **33.3 FPS** with CPU pre- and post-processing, **211.7 FPS** with everything in one CUDA Graph, **244.5 FPS** with three frames in flight.
<!-- RESULTS:END -->

![Frames per second of D-FINE-M INT8 from a 1920x1080 frame to boxes, step by step](docs/figures/end_to_end_1920.png)

![Latency and mAP of FP32, FP16 and INT8 at 640x640 for D-FINE-M and YOLO26m](docs/figures/ladder_640.png)

![Latency saved by INT8 at 640x640 and 1920x1088, with and without a CUDA Graph](docs/figures/int8_gain.png)

Two findings came out of the measurements:

- **TensorRT 11.5 can compute a fused attention wrongly, without an error.** D-FINE-M with INT8 attention drops to almost zero mAP in TensorRT 11.5 and is correct in TensorRT 10.16 and ONNX Runtime. Keeping the attention MatMuls in FP16 avoids it. Issue: [NVIDIA/TensorRT#5020](https://github.com/NVIDIA/TensorRT/issues/5020).
- **INT8 can cap the scores of YOLO26's NMS-free head.** An INT8 score path clips the scores at the highest score of the first image in the calibration list; in the 1920 list used here that was 0.333, and no detection reached 0.5. Keeping the score selection in float removes the limit. Pull request, merged on 20 December 2026: [ultralytics/ultralytics#27859](https://github.com/ultralytics/ultralytics/pull/27859). The validation posted on the pull request page by Glenn Jocher (Ultralytics) (numbers from that page, not from `results/`): on Blackwell the cap was 0.3330; COCO val2017 at 640, mAP50-95 before → after: YOLO26n 0.3894 → 0.3927, YOLO26s 0.4682 → 0.4699, YOLO26m 0.5154 → 0.5196.

The INT8 configuration of YOLO26m keeps the head's score selection and its class branch in float. Keeping the class branch in float is also what Ultralytics' current main branch does ([#27775](https://github.com/ultralytics/ultralytics/pull/27775)).

Notes on the D-FINE-M INT8 and FP8 numbers:

<!-- NOTES:START (scripts/release_tables.py) -->
- On the 1920x1088-adapted D-FINE-M, INT8 (D2 final) reaches mAP50-95 0.5041 against 0.5142 for FP16, a loss of 1.01 points. A diagnostic variant that leaves the first half of the encoder in FP16 reaches 0.5124, a loss of 0.19 points; with a CUDA Graph it takes 4.335 ms against 5.207 ms for FP16 and 3.796 ms for INT8, which is 62% of INT8's gain.
- The 1920x1088 INT8 result depends strongly on the first image of the calibration list: changing only the first image moved mAP50-95 from 0.5041 to 0.4465 (typical image) and 0.3266 (highest-score image); each is one build, and ONNX Runtime agrees within 0.002 (section 9).
- The INT8 loss of D-FINE-M at 640x640 is 0.24 points for the calibration list used here, but changing only the first image of that list moved it between 0.19 and 0.99 points; the main number did not change.
- At 640x640 the loss points to the scales of the three backbone outputs that feed the encoder's input_proj convolutions: replacing only these three scales of the first-high model with those of the first-typical model moves TensorRT mAP50-95 from 0.5124 to 0.5211 (ONNX Runtime 0.5121 to 0.5204). It is one build, no single tensor was swapped alone, and it was not tested at 1920x1088. Next step: calibrate these three tensors independently of the first image (max or percentile).
- FP8 (E4M3) in the layers where INT8 (D2 final) is used loses 0.16 points at 640x640 and 0.11 at 1920x1088 (adapted weights), against 0.24 and 1.01 for INT8. With a CUDA Graph it is 10.1% faster than FP16 at 640x640 and 16.8% at 1920x1088, against 16.8% and 27.2% for INT8.
- On the RTX 4080 (Ada), TensorRT 11.5 and 10.16 do not accept FP8 and INT8 in the same network (an error at build time; the engine builder allows it only on Blackwell and later), so no engine mixes the two.
- Two builds of the same INT8 or FP8 ONNX differ in 39 to 92 detections (score at least 0.5) on 64 images (FP16: 1 to 3), so every configuration is measured with three builds.
<!-- NOTES:END -->

All tables, with the ranges over the engine builds and the rows they come from, are in [docs/RESULTS.md](docs/RESULTS.md).

### Calibration order sensitivity: possible mitigations (not yet tested)

None of these has been tried in this repository.

- **Cause:** ONNX Runtime's entropy calibration builds each histogram from the range of the first calibration batch, so the bin width depends on which image comes first (see section 5.2 of [docs/RESULTS.md](docs/RESULTS.md)).
- **Two-pass calibration:** collect each tensor's min/max over the whole calibration set first, then build the histogram on that fixed range and run entropy. Whether ModelOpt 0.49 exposes this has not been checked.
- **Order-independent methods only on the sensitive tensors**, e.g. the three encoder input_proj inputs found at 640x640, and entropy elsewhere. Max is available in ModelOpt 0.49; percentile is not exposed by `quantize()` ([docs/trt_notes.md](docs/trt_notes.md), section 2).
- **FP8 here uses max,** which does not depend on the order by construction; no order trial was run for FP8.
- **Do not quantize ops that bring no speed-up,** e.g. TopK and Flatten on YOLO26's score path (the fix merged in [ultralytics#27859](https://github.com/ultralytics/ultralytics/pull/27859)).
- **Larger calibration batches** reduce, but do not remove, the dependence on the first batch.
- **QAT** removes calibration order from the picture, at the highest cost.
- **Always check:** calibrate with two or three different orders and compare mAP.

## Hardware and software

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4080 (desktop), graphics clock locked at 2505 MHz |
| System | Windows 11, WSL2; everything runs inside WSL |
| TensorRT | 11.5.0.63 (10.16.1.11 for one side experiment) |
| Quantization | NVIDIA ModelOpt 0.49.0, explicit Q/DQ; FP16 with ModelOpt AutoCast |
| Others | PyTorch 2.15.0 (CUDA 13.2), ONNX Runtime 1.30.0, Python 3.11.9 |
| Models | D-FINE-M, COCO weights ([docs/baseline.md](docs/baseline.md)); YOLO26m, Ultralytics 8.4.242 ([docs/baseline_yolo26.md](docs/baseline_yolo26.md)) |

## How it is measured

- **Clock:** the graphics clock is locked and sampled during every run. A run that leaves the locked clock is visible in its row.
- **Builds:** TensorRT builds of the same model differ, so every latency configuration is built three times. A build's value is the median of three repeats, a configuration's value the median of its builds, and the tables show the fastest and slowest build.
- **Rounds:** configurations that are compared are measured in turn in the same round.
- **Model-only** is one inference with inputs and outputs on the GPU. **End-to-end** runs from the decoded image in host memory to the final boxes in host memory.
- **Accuracy** is COCO val2017, all 5000 images, pycocotools. Pre- and post-processing are the same for every precision. Each INT8 model is also evaluated in ONNX Runtime, to separate quantization loss from engine faults.
- **Calibration** uses 500 train2017 images from a fixed list, never validation images.
- **Noise:** differences smaller than the range over the builds are not called results.

The full protocol and the schema of the result rows are in [docs/protocol.md](docs/protocol.md).

## Reproducing the measurements

You need an NVIDIA GPU with a TensorRT 11.5 driver, about 21 GB for the unpacked COCO 2017 images and annotations, and room for the engines. Engine files are not portable between GPUs, so every engine is built locally. Latency on another GPU will differ; the accuracy numbers should not, beyond the differences between builds.

Clone the repository to `~/projects/dfine-tensorrt-quantization`: the GPU lock and the YOLO26m scripts look for it there.

**1. Environment**

```bash
conda env create -p ./.condaenv -f env/environment.yml
./.condaenv/bin/python -m pip install -r env/requirements-main.txt -c env/constraints-main.txt
source scripts/env.sh
```

`env/environment-yolo.yml` (YOLO26m) and `env/environment-trt10.yml` (TensorRT 10.16) work the same way.

**2. Models and data**

```bash
git clone https://github.com/Peterande/D-FINE third_party/D-FINE
git -C third_party/D-FINE checkout c09540b2475cc6eff45b1e1322bbb28eea19bb26
```

Put the D-FINE-M checkpoint into `data/weights/dfine_m_coco.pth` and YOLO26m into `data/weights/yolo26m.pt`; links and SHA-256 values are in the two baseline documents. COCO 2017 goes to `data/coco/{train2017,val2017,annotations}`.

**3. Lock the clock.** On Windows, as administrator: `nvidia-smi -lgc 2505,2505`. `latency.py --clock-mode locked --lock-mhz 2505` checks the lock under load and stops if it is not there.

**4. D-FINE-M at 640x640** (`scripts/gpu_run.sh` makes sure only one job uses the GPU)

```bash
python scripts/export_onnx.py --experiment D1
scripts/gpu_run.sh python scripts/autocast_fp16.py --data real --experiment D1
scripts/gpu_run.sh python scripts/d2_quantize.py --method entropy --images 500
python scripts/d2_derive.py --base D2_quantize_entropy-n500.json --tag encoder-decoder-noattn-nocoord-entropy-n500 \
  --strip /model/backbone/ '.*self_attn/MatMul_[34]$' '/model/decoder/decoder/(Add|Clip)(_\d+)?$' '.*cross_attn/(Add|Mul_\d+)$'
scripts/gpu_run.sh python scripts/build_trt.py engines/dfine-m_fp16_autocast.onnx --experiment D1 --precision fp16 --tf32 on --lock-mhz 2505
scripts/gpu_run.sh python scripts/eval_coco.py --backend tensorrt --engine engines/<engine> --precision fp16 --tf32 on --experiment D1
scripts/gpu_run.sh python scripts/latency.py --backend tensorrt --engine engines/<engine> --precision fp16 --tf32 on --clock-mode locked --lock-mhz 2505 --experiment D1
```

**5. The other phases**

| Phase | What | Entry point |
|---|---|---|
| D2 | INT8 variants of D-FINE-M, the attention fault | `scripts/d2_engine.py`, `scripts/d2_kademeli.py` |
| D2b, D4, D4b | 1920x1088, CUDA Graph | `scripts/d2b_run.py`, `scripts/d4_run.py`, `scripts/d4b_run.py` |
| D2yan | TensorRT 10.16 against 11.5 | `scripts/d2yan_run.py` |
| NV | standalone reproducer of the attention fault, no weights needed ([NVIDIA/TensorRT#5020](https://github.com/NVIDIA/TensorRT/issues/5020)) | `results/NV_mha_issue/nv_mha_repro.py` |
| D5, D5b, D5c | YOLO26m, where its INT8 loss sits | `scripts/d5_export.py`, `d5_calib.py`, `d5_fp16.py`, then `scripts/d5_gpu.py --phase d5`, `d5b`, `d5c` |
| U1, U2, U3 | end-to-end pipeline, frames in flight, two cameras | `scripts/u1_frames.py`, `u1_run.py round`, `u1_fused.py round`, `u2_run.py round`, `u3_engines.py`, `u3_run.py round` |
| F1920 | adapting D-FINE-M to 1920x1088 | `scripts/f1920_train.py`, `scripts/f1920b_drive.py`, `scripts/f1920b_eval.py` |

Each script's docstring says what it does and which files it writes. `python scripts/release_tables.py` and `python scripts/release_figures.py` rebuild the tables and figures from `results/`.

## Limits

- One GPU, one machine, under WSL2. Phase D1b compares WSL2 with native Windows on the same GPU (`reports/D1b_2026-12-16.md`).
- Both models are trained at 640x640. The 1920x1088 sections measure speed; only the fine-tuned weights have a meaningful accuracy there.
- The 1920x1088 training and test images are COCO images enlarged to that size, not real high-resolution images.
- The fine-tuned weights are not published: they were trained on enlarged images to make the accuracy comparison at this size possible, and are not meant for use.
- Accuracy is measured on one build per configuration.

## License

This repository is MIT-licensed ([LICENSE](LICENSE)), except for these files, which are under AGPL-3.0 ([LICENSES/AGPL-3.0.txt](LICENSES/AGPL-3.0.txt)):

- `scripts/d5*.py` and `scripts/yolo_*.py`: `d5_yolo.py` contains lines copied from Ultralytics, and the YOLO26m scripts depend on Ultralytics or on that file.
- `scripts/release_data.py`, `release_tables.py`, `release_figures.py`, `linkedin_sources.py` and `r1_yolo_scores.py`: they import the scripts above.
- `reports/D5c_ultralytics_pr/head_pattern.patch`: a patch to Ultralytics' code.

Each of them says so in its first line. Third-party software, weights and data are listed in [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).

## Layout

| Path | Contents |
|---|---|
| `scripts/` | measurement, evaluation and table scripts |
| `results/` | result rows (JSONL, one line per run), timings, engine layer dumps |
| `docs/` | results, protocol, baselines, TensorRT notes, figures |
| `reports/` | the report of each phase, in Turkish |
| `env/` | pinned environments |
| `data/`, `engines/`, `third_party/` | datasets, weights, engines and external repositories; not committed |
