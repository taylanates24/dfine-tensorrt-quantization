# YOLO26 and TensorRT: export notes and license

For Ultralytics 8.4.242 with TensorRT 11.5.0.63. Written in D5a from documentation and source code. **Nothing here was run:**
no export, no engine. Links point to the tag `v8.4.242`. Sources: **[doc]**, **[code]**, **[inferred]** as in
`docs/trt_notes.md`.

## 1. How Ultralytics exports to TensorRT 11

`model.export(format="engine", quantize=...)` first writes an FP32 ONNX file. On TensorRT 11 it then changes the precision in
the ONNX graph with NVIDIA ModelOpt and builds the engine
([`engine.py`](https://github.com/ultralytics/ultralytics/blob/v8.4.242/ultralytics/utils/export/engine.py#L143),
[docs](https://github.com/ultralytics/ultralytics/blob/v8.4.242/docs/en/integrations/tensorrt.md#exporting-tensorrt-with-int8-quantization)).
[doc] [code] This is the same approach as ours. Its own `IInt8Calibrator` is used only on TensorRT 7 to 10.

| Question | Answer for TensorRT 11 | Source |
|---|---|---|
| FP16 | ModelOpt AutoCast | doc, code |
| INT8 | ModelOpt ONNX PTQ, explicit Q/DQ nodes | doc, code |
| Calibration method | `entropy`. The call passes no method, so ModelOpt's default applies | doc, code |
| Calibration device | CPU | doc, code |
| Number of images | The first batches of a fixed shuffled order, until 512 images are reached | code |
| Default data if `data` is missing | `coco8.yaml`, whose val split has 4 images, with a warning | doc, code |
| Default split | `val` | doc, code |
| NMS in the engine | Only with `nms=True`. The default exports raw one-to-many outputs, `nms=False` the NMS-free head | [doc](https://docs.ultralytics.com/guides/end2end-detection) |

### The `entropy` change

Release [8.4.217](https://github.com/ultralytics/ultralytics/releases/tag/v8.4.217) changed the TensorRT 11 calibration from
`max` to `entropy` ([PR 27340](https://github.com/ultralytics/ultralytics/pull/27340)). Checked in the packages: 8.4.216
passes `calibration_method="max"`, 8.4.217 and 8.4.242 pass no method. [code]

Ultralytics' numbers for YOLO26m from that PR (RTX PRO 6000 Blackwell, TensorRT 11.5.0.63, ModelOpt 0.48.0, static batch 1,
128 images of `coco128`): [doc]

| FP16 | INT8 `max` | INT8 `entropy` |
|---:|---:|---:|
| 0.5267 | 0.5156 | 0.5187 |

The benchmark table in the TensorRT docs was made with 8.4.211, so its INT8 values still come from `max`. [doc] + [inferred]

## 2. Differences from our D-FINE path

| | Our path (D1, D2) | Ultralytics export |
|---|---|---|
| ONNX opset | 19 | 18, the highest it selects for this torch version [code] |
| Graph simplification | None | `onnxslim`, on by default [code] |
| AutoCast range limit `data_max` | 512 (ModelOpt default) | 65504, so that box decoding stays in FP16 [code] |
| AutoCast calibration input | 128 train2017 images | One image, `bus.jpg` from the package [code] |
| INT8 calibration images | train2017, fixed seed, list saved | `val` split unless `split` is set, order fixed but the list is not saved [code] |
| INT8 excluded nodes | ModelOpt defaults | Also the head's output convolutions and DFL [code] |
| Precision of the rest of the INT8 model | FP16 | FP16, or FP32 first if `nms=True` [code] |
| Engine file | Plain engine | 4 bytes and a JSON header before the engine [code] |
| Layer details in the engine | `ProfilingVerbosity.DETAILED` | Not set on TensorRT 11, so a layer dump would only give names [code] + [inferred] |
| Builds per configuration, clock check | 3, recorded | One, not recorded |

- **Calibrating on `val` breaks our protocol,** which allows train2017 only. `split=train` avoids it. [inferred]
- **The exporter writes its intermediate files,** `yolo26m.onnx`, `yolo26m.fp16.onnx` and `yolo26m.int8.onnx`, next to the
  engine. [doc] `scripts/build_trt.py` could build engines from them, with our settings and records. [inferred]
- It needs `nvidia-modelopt[onnx]>=0.48`. `.condaenv-yolo` does not contain it, because D5a makes no export.

## 3. Options for D5

The choice is the project owner's.

### Option A: the same path as D-FINE

FP32 ONNX from Ultralytics' ONNX export, then our own AutoCast, PTQ and build scripts.

- **For:** differences between D-FINE and YOLO26 come from the models, not from the tools. Calibration data, 3 builds, clock
  check and layer dumps follow the protocol.
- **Against:** our scripts need changes, because the output names and the pre-processing differ. The result is not what an
  Ultralytics user gets, and may be worse, because the head's output convolutions are then quantized.

### Option B: Ultralytics' own export

`format="engine"` with `quantize=16` and `quantize=8`, `data` and `split=train`.

- **For:** it is the recommended path of the model's authors, with exclusions chosen for its head. The result can be compared
  with their published TensorRT numbers.
- **Against:** the recipe differs from D-FINE's in the points above, so a smaller or larger INT8 loss cannot be assigned to
  the model. The engine has no layer details, and the protocol requires a layer dump. Engines would have to be rebuilt from the
  intermediate ONNX files with `build_trt.py`.

**Suggestion:** A as the main measurement. One extra INT8 run with Ultralytics' node exclusions, built by our script, would show
how much of a difference the recipe makes. [inferred]

### Project rule for both options: ModelOpt gets a copy

ModelOpt can overwrite the ONNX file it is given (seen in D2). A shared ONNX file is therefore never passed to ModelOpt
directly, only a temporary copy of it. In option A our scripts make the copy. In option B Ultralytics passes the ONNX file
it has just exported to ModelOpt (`utils/export/engine.py`), so each export must run in its own output folder, from a copy of
the weights, and the shared FP32 ONNX must not lie in that folder.

## 4. License

What the sources say. This is not legal advice or an interpretation.

- **Ultralytics code:** AGPL-3.0. The package metadata, the
  [LICENSE](https://github.com/ultralytics/ultralytics/blob/v8.4.242/LICENSE) file and the
  [README](https://github.com/ultralytics/ultralytics/blob/v8.4.242/README.md) say so. The README also offers an Enterprise
  License for commercial use.
- **Weights:** they are published in [ultralytics/assets](https://github.com/ultralytics/assets), which GitHub lists as
  AGPL-3.0. The [license page](https://www.ultralytics.com/license) says: "All Ultralytics YOLO trained models fall under the
  AGPL-3.0 License by default."
- **This repository** is under the MIT License (`LICENSE`).

What AGPL-3.0 says about the points that matter for a repository:

| Section | Text |
|---|---|
| 0 | To "modify" a work is "to copy from or adapt all or part of the work in a fashion requiring copyright permission". A "covered work" is "either the unmodified Program or a work based on the Program" |
| 5(c) | Who conveys a modified version "must license the entire work, as a whole, under this License to anyone who comes into possession of a copy" |
| 5, last paragraph | Including a covered work in an "aggregate" with "separate and independent works" does not apply the license to the other parts |
| 6 | Who conveys a covered work in object code form must also convey the "Corresponding Source" |
| 13 | A modified version must offer its Corresponding Source to "all users interacting with it remotely through a computer network" |

What Ultralytics says on its [license page](https://www.ultralytics.com/license): whoever uses "Ultralytics YOLO code, models,
architectures, training pipelines, or trained/fine-tuned models" must either "Open-source your entire project under AGPL-3.0" or
obtain an Enterprise License. It adds that this also applies to use "only internally or for R&D".

State of this repository, as facts:

- No Ultralytics code, weights, ONNX file or engine is committed. `data/`, `engines/` and `.condaenv-yolo/` are in `.gitignore`.
- `scripts/d5a_eval.py` imports `ultralytics` and subclasses its `DetectionValidator`.
- The results of evaluating YOLO26m are planned to be published.

Whether the MIT License can stay as it is for these parts is an open question for the project owner.
