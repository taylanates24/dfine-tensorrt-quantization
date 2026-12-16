# TensorRT and ModelOpt notes

For the versions pinned in `requirements.lock`: TensorRT 11.5.0.63 (CUDA 13), ModelOpt 0.49.0, ONNX Runtime 1.30.0.
Checked in D0, December 2026. Corrected and extended in D1.

Each statement is marked with its source:

- **[doc]** official documentation
- **[code]** installed package source or docstring. The ModelOpt files linked here match the GitHub tag `0.49.0`.
- **[inferred]** our conclusion, not stated by a source
- **[measured]** seen in our own engines or runs

The TensorRT links point to `latest`, which was 11.5.0 when this was written. The ModelOpt guides are built from a
development version, so the code was used wherever the two could differ.

## 1. FP16 engines: AutoCast, then a normal build

1. Convert the FP32 ONNX model. AutoCast inserts `Cast` nodes and writes a mixed FP32/FP16 model:
   `python -m modelopt.onnx.autocast --onnx_path model.onnx --output_path model_fp16.onnx`
   ([migration patterns](https://docs.nvidia.com/deeplearning/tensorrt/latest/api/migration/tensorrt-10x-to-11x-python-api-patterns.html)) [doc]
2. Parse it with `trt.OnnxParser` and build it with `trt.Builder`. TensorRT then uses the types in the model.

- `BuilderFlag.FP16` and `BuilderFlag.INT8` are gone. `trt.BuilderFlag` in the installed package has neither. [code]
- Every network is strongly typed. `NetworkDefinitionCreationFlag.STRONGLY_TYPED` still exists, but it is "retained for
  API compatibility but is ignored". [code]

### TF32 is on by default

`BuilderFlag.TF32` lets FP32 layers compute inner products with inputs rounded to 10-bit mantissas. Its docstring says
"Enabled by default". [code]

To turn it off, call `config.clear_flag(trt.BuilderFlag.TF32)` before the build. `clear_flag` "clears the builder mode
flag from the enabled flags"
([BuilderConfig](https://docs.nvidia.com/deeplearning/tensorrt/latest/_static/python-api/infer/Core/BuilderConfig.html)).
The flag is still valid in strongly typed networks, because it "controls TF32 Tensor Core usage for FP32 types"
([precision control](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/precision-control.html)). [doc]

An engine built from the FP32 model therefore runs some matrix products and convolutions in TF32 by default. In D1, 93
layers of the default D-FINE-M engine used a kernel with `tf32` in its name. The strict FP32 engine had none.
[measured, `results/layers/`]
PyTorch also allows TF32 in cuDNN convolutions by default. `docs/protocol.md` says how the FP32 steps handle TF32: one
TensorRT run with it off and one with it on.

### Which nodes AutoCast keeps in FP32

The default is FP16. A node stays in FP32 if any of these rules matches
([`nodeclassifier.py`](https://github.com/NVIDIA/Model-Optimizer/blob/0.49.0/modelopt/onnx/autocast/nodeclassifier.py),
[`convert.py`](https://github.com/NVIDIA/Model-Optimizer/blob/0.49.0/modelopt/onnx/autocast/convert.py)): [code]

| Rule | Default |
|---|---|
| An input or output has an absolute value above `data_max` | 512 |
| An FP32 initializer has an absolute value above `init_max` | 65504, the FP16 maximum |
| The node is part of a decomposed RMSNorm/LayerNorm variance (square → `ReduceMean` → `Add` → `Sqrt`) | always on |
| The node name matches `nodes_to_exclude` | empty |
| The op type is in `op_types_to_exclude` | empty |
| The reduction depth is above `max_depth_of_reduction` | off |
| A `custom_rule` matches | none |

- **Op types:** there is no default list of sensitive op types. `Upsample`, `NonMaxSuppression` and `Celu` always stay in
  FP32, and so does any op whose ONNX schema has no FP16 support at the model's opset
  ([`precisionconverter.py`](https://github.com/NVIDIA/Model-Optimizer/blob/0.49.0/modelopt/onnx/autocast/precisionconverter.py)).
  For `Resize`, only the scales input stays in FP32. [code]
- **Overrides:** `nodes_to_include` and `op_types_to_include` force FP16 even if a rule above matches, except for ops
  without FP16 support. [code]
- **Before the rules run,** AutoCast fuses decomposed LayerNorm patterns into `LayerNormalization`. [code]

### Calibration data

It is optional. The value range rule needs real tensor values, so AutoCast runs the FP32 model in ONNX Runtime, on the
CPU by default. Without `--calibration_data` it uses random input
([guide](https://nvidia.github.io/Model-Optimizer/guides/8_autocast.html)). [doc]
It accepts an `.npz` file, a folder of `.npz` files or a Polygraphy `.json` file. [code]

Random input does not produce realistic activations, so D1 should pass real preprocessed images. [inferred]

### Other defaults

- `keep_io_types` is off, so the model's inputs and outputs become FP16 too. [code]
- The opset is kept, with a minimum of 13 for FP16. The `convert_to_mixed_precision` docstring says 19, but the code
  uses 13. [code]
- AutoCast "does not yet support quantized models", so INT8 models get their FP16 part from the PTQ tool (section 2).
  [doc]

## 2. INT8 calibration methods in ModelOpt ONNX PTQ

For INT8, ModelOpt offers **`entropy` (default) and `max`**. **There is no percentile option.**
([guide](https://nvidia.github.io/Model-Optimizer/guides/_onnx_quantization.html) [doc],
[`int8.py`](https://github.com/NVIDIA/Model-Optimizer/blob/0.49.0/modelopt/onnx/quantization/int8.py) [code])

- **Silent fallback in Python:** `int8.py` uses entropy for `"entropy"` and MinMax for any other value. Calling
  `quantize(calibration_method="percentile")` would run max calibration without an error. The command line rejects
  unknown names. Our scripts must call `check_calib_method` first, which stops on any other name. [code]
- **Percentile exists lower down:** ModelOpt's patched ONNX Runtime code
  ([`ort_quantization.py`](https://github.com/NVIDIA/Model-Optimizer/blob/0.49.0/modelopt/onnx/quantization/ort_quantization.py))
  can create percentile (default 99.999) and distribution calibrators, but `quantize()` does not expose them. [code]
- **A possible way to percentile:** `calibration_cache_path` accepts activation ranges computed elsewhere. It would need
  its own test. [inferred]

Other defaults that matter for us: [code]

| Option | Default | Effect |
|---|---|---|
| `high_precision_dtype` | `fp16` | Layers that are not quantized become FP16, not FP32 |
| `calibration_eps` | `cpu`, `cuda:0`, `trt` | ONNX Runtime providers used for calibration |
| `calibration_data` | none | Random data is used if nothing is passed |
| `autotune` | off | Searches Q/DQ placement using TensorRT latency |

## 3. `trtexec`

The pip packages do not contain it: "Pip wheels do not include trtexec"
([pip page](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/install-pip.html)) [doc]. No
`trtexec` program exists in our environment either.

**Plan:** build engines with the Python API. If `trtexec` is needed later, the
[tar package](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/install-tar.html) contains it and
installs without root [doc]. We did not try it.

## 4. Per-layer precision and kernel

Build with `config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED`. The default, `LAYER_NAMES_ONLY`, only gives
names. Then: [code]

```python
inspector = engine.create_engine_inspector()
info = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
```

Fields of each layer in the detailed output
([engine tools](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-tools.html)): [doc]

| Field | Use |
|---|---|
| `Inputs`, `Outputs`, `Constants` → `Datatype` | Precision of each tensor, e.g. `Int8` |
| `Inputs`, `Outputs` → `Format` | Memory layout |
| `TacticName` | The kernel TensorRT chose, e.g. `sm80_trt_conv_act_pool_v3_…` |
| `LayerType`, `Name` | Layer kind and name |
| `Metadata` | The ONNX nodes fused into the layer |

There is no single "precision" field. `scripts/layer_precision.py` takes it from the types of all inputs and outputs, and
counts stream synchronization and `NoOp` layers separately. TF32 cannot be seen in `Datatype`, because the tensors are
still FP32, but it is part of the kernel name, e.g. `sm80_xmma_gemm_f32f32_tf32f32_f32_…`. The script counts these as
`tf32_kernels`. [measured in D1]

**Time per layer:** subclass `trt.IProfiler`, implement `report_layer_time(layer_name, ms)` and assign it to
`context.profiler`. The profiler may slow down inference, so profiled runs must not be used as latency results. [code]

## 5. TensorRT 11 on Windows, for D1b

Read only, nothing was installed. Windows 11 x64 is supported. Driver r580 or later is needed for CUDA 13
([prerequisites](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/prerequisites.html)) [doc].
The current driver, 621.47, meets this.

| | pip | zip |
|---|---|---|
| Install | `python -m pip install tensorrt==11.5.0.63` | Extract the zip, then add `<installpath>\bin` to `PATH` |
| CUDA Toolkit | Not listed as a separate step | Must be installed |
| `trtexec` | No | Yes |
| C++ headers | No | Yes |
| Source | [pip page](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/install-pip.html) | [zip page](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/install-zip.html) |

Windows x64 wheels for 11.5.0.63 exist on PyPI (bindings, including Python 3.11) and on NVIDIA's package index
(libraries). **pip is the better fit for D1b,** because the same Python scripts and the same TensorRT version can be used
on both systems. [inferred]
