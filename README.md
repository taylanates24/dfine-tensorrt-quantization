# dfine-tensorrt-quantization

Measuring what each TensorRT precision step costs and buys for real-time object
detection on a desktop GPU.

- **Models:** D-FINE-M (main) and YOLO26m (comparison baseline)
- **Steps:** PyTorch FP32 → ONNX → TensorRT FP32 → FP16 → INT8 PTQ → mixed precision
- **Metrics:** latency, GPU memory and COCO val2017 mAP
- **Question:** where does the INT8 accuracy loss come from, by block and by setting?

Status: work in progress (phase D0, setup and PyTorch FP32 baseline).

## Layout

| Path | Contents |
|---|---|
| `scripts/` | measurement, evaluation and table scripts |
| `results/` | run results (JSONL, one line per run); `results/layers/` holds engine layer dumps |
| `docs/` | measurement protocol, baseline, TensorRT notes, memory method |
| `reports/` | phase reports (in Turkish) |
| `third_party/` | external repositories, pinned by commit (not committed) |
| `data/`, `engines/` | datasets, weights and engines (not committed) |

The measurement rules are in `docs/protocol.md`.
