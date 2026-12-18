# Third-party software and data

Package licenses are those declared in the metadata of the installed versions. License texts: `LICENSES/AGPL-3.0.txt`, `LICENSES/Apache-2.0.txt`.

## Files under AGPL-3.0

Each says so in its first line; the rest of the repository is MIT.

- `scripts/d5*.py`, `scripts/yolo_*.py`
- `scripts/release_data.py`, `scripts/release_tables.py`, `scripts/release_figures.py`, `scripts/linkedin_sources.py`, `scripts/r1_yolo_scores.py`, which import them
- `reports/D5c_ultralytics_pr/head_pattern.patch`

## Contained in this repository

| What | Where | Origin and license |
|---|---|---|
| One 256x256 weight matrix and activations of D-FINE-M's encoder attention | `results/D2_mha_repro/`, `results/NV_mha_issue/from_D2_mha_repro/` | extracted from the COCO checkpoint of [D-FINE](https://github.com/Peterande/D-FINE), Apache-2.0 |
| Training configuration that includes and overrides D-FINE's | `configs/f1920/` | written here, based on D-FINE's options, Apache-2.0 |
| `head_output_pattern`, a function of a few lines | `scripts/d5_yolo.py`, also as a regular expression in `scripts/d5b_pattern.py` | copied from [Ultralytics](https://github.com/ultralytics/ultralytics) 8.4.242, AGPL-3.0 |
| Patch to `head_output_pattern` | `reports/D5c_ultralytics_pr/head_pattern.patch` | changes [Ultralytics](https://github.com/ultralytics/ultralytics) main, AGPL-3.0 |
| `letterbox` and the YOLO26 pre- and post-processing | `scripts/d5_yolo.py`, `scripts/yolo_pipeline.py` | written here to give the same result as Ultralytics' code |
| COCO image ids, file names and detections | `results/` | [COCO](https://cocodataset.org/#termsofuse): annotations CC BY 4.0; no images are included |

## Needed to run it, not included

| What | License |
|---|---|
| TensorRT 11.5.0.63 and 10.16.1.11 | NVIDIA proprietary |
| ModelOpt 0.49.0, ONNX 1.21.0, Polygraphy 0.53.6, OpenCV 5.1.0.95 | Apache-2.0 |
| ONNX Runtime 1.30.0, CuPy 14.2.0 | MIT |
| PyTorch 2.15.0 | declared as a combination of Apache-2.0, BSD and others |
| pycocotools 2.0.11, torchvision 0.29.2 | BSD |
| Ultralytics 8.4.242 and the YOLO26m weights | AGPL-3.0 or an Ultralytics Enterprise License |
| D-FINE and its COCO checkpoint | Apache-2.0 |

Scripts that import Ultralytics: `d5_exclusions.py`, `d5_export.py`, `d5a_eval.py`, `yolo_check_prepost.py`, `yolo_pipeline.py`.
