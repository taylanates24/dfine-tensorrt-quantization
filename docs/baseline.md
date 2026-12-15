# D-FINE-M baseline

## Source

| Item | Value |
|---|---|
| Repository | https://github.com/Peterande/D-FINE |
| Commit | `c09540b2475cc6eff45b1e1322bbb28eea19bb26` |
| Config | `configs/dfine/dfine_hgnetv2_m_coco.yml` |
| Checkpoint | https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_m_coco.pth |
| Checkpoint SHA-256 | `b44a7586bf490858c7b8bce9e44bd025cb88724df9a07a8deb3ae1c12e608195` |
| Training data | COCO only (no Objects365 pre-training) |

The repository is cloned into `third_party/D-FINE`, which is not committed:

```
git clone https://github.com/Peterande/D-FINE third_party/D-FINE
git -C third_party/D-FINE checkout c09540b2475cc6eff45b1e1322bbb28eea19bb26
```

## Published accuracy

- **Model table:** AP val is 52.3 for "D-FINE-M, COCO". The notes under the table say AP val is measured on
  MSCOCO val2017. Source: [README](https://github.com/Peterande/D-FINE/blob/c09540b2475cc6eff45b1e1322bbb28eea19bb26/README.md#model-zoo).
- **Training log:** the best epoch is 120, with mAP50-95 0.5227761476170245. The log also gives mAP50 0.698 and
  AP small/medium/large 0.332/0.565/0.702. Source:
  [log](https://raw.githubusercontent.com/Peterande/storage/refs/heads/master/logs/coco/dfine_m_coco_log.txt),
  excerpt in `results/published/dfine_m_coco_eval_excerpt.txt`.

The table value is the log value rounded to one decimal. The log value is the reference for our difference,
because it has more digits.

## Published evaluation settings

From the config at the commit above:

- Input 640×640, plain resize without padding or aspect ratio, pixel values scaled to 0–1, no mean/std.
- Top 300 predictions per image, no score threshold, no NMS.
- EMA weights. The released checkpoint holds one set of weights under `model`.
- Validation batch size 64. AMP is used in training only; the evaluation loop runs in FP32.
- Metrics come from `faster-coco-eval`. This project reports `pycocotools` numbers.

The published latency (5.62 ms) is for a T4 with FP16 and TensorRT 10.4.0, so it is not comparable to ours.

## Our result

Measured rows are in `results/D0.jsonl`. The comparison is in the D0 phase report.
