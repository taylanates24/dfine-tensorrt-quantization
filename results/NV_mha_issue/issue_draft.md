<!--
Draft written before filing. Filed as NVIDIA/TensorRT#5020 (https://github.com/NVIDIA/TensorRT/issues/5020); the posted text may differ from this draft.
Form: a comment on NVIDIA/TensorRT#4826 ("TRT 11.2: Transpose of a network input folded into a fused MHA operand with
the permutation applied to the shape but not to the strides", open), because the measurements below look like the same
failure: a fused MHA kernel reads an operand that went through a transpose in the wrong memory order. Related, also open:
#5001 (TRT 11.5, FP16, K from Reshape + Transpose, RTX 3050 Laptop). If a separate issue is preferred, the same text works
with the title: "TRT 11.5 regression: fused INT8 MHA (_gemm_mha_v2) reads V in the wrong order when V is Reshape + Transpose
of a projection (correct in 10.16.1), sm_89"
-->

## Description

Another data point for this issue, with INT8 explicit quantization and on Ada (sm_89): in TensorRT 11.5.0.63 a fused
multi-head attention returns a wrong result when the V operand is `Reshape` + `Transpose` of a projection inside the
network. The same ONNX model is correct in TensorRT 10.16.1.11, which fuses it with a `_gemm_mha_v2` kernel too, so for
this case it is a regression. A 5-node plain FP16 attention with no `Transpose` at all is also wrong in 11.5.

We found it in a public detection model while building an open-source INT8 quantization benchmark. The reproducer below
uses only random weights and inputs (NumPy, fixed seed); no model weights are involved.

**Measured** (relative L2 error `||a - b|| / ||b||` of the network output, 400 tokens, 8 heads, head size 32, batch 1):

| Case | TensorRT | Fused kernel | Error vs NumPy (float64) | Error vs ONNX Runtime (CPU) | Wrong builds |
|---|---|---|---:|---:|---:|
| INT8 Q/DQ attention, V = Transpose(Reshape(MatMul + Add)) | 11.5.0.63 | `_gemm_mha_v2_0x6d9ebe454e4511a2af1d0f8cfcbeaeba` | 1.4090 | 1.4091 | 3 of 3 |
| same ONNX file | 10.16.1.11 | `_gemm_mha_v2_0x7dc300a33bdd794903ea541fd5e57cfb` | 0.0270 | 0.0270 | 0 of 3 |
| same, but V is a network input `[B*H, N, D]` | 11.5.0.63 | `_gemm_mha_v2_0x884d592f09f87dcd8da0503c28aafbcc` | 0.0247 | 0.0248 | 0 of 3 |
| plain FP16, 5 nodes, Q `[B*H,N,D]`, K `[B*H,D,N]`, V `[B*H,N,D]` network inputs | 11.5.0.63 | `_gemm_mha_v1_0xfc0a58dc5e6cf11006af42d8da281ce8` | 1.4169 | 1.4169 | 3 of 3 |
| same 5-node model | 10.16.1.11 | not fused | 0.0035 | 0.0035 | 0 of 3 |

ONNX Runtime agrees with NumPy to 0.0035 (INT8 model) and 0.0002 (FP16 model). An error of 0.02 to 0.03 is the expected
INT8 rounding; an error near 1.41 (about sqrt(2)) means the output is roughly uncorrelated with the reference. Every build
uses a new builder and an empty timing cache; the 11.5 result is the same in 3 separate Python processes. Polygraphy
(`polygraphy run model.onnx --trt --onnxrt`) reports the same mismatch for both 11.5 cases.

**Boundaries in 11.5 (INT8 model unless stated):**
- Wrong with 100 and 400 tokens, 4, 8 and 16 heads, head size 16, 32 and 64, batch 1 and 4, builder optimization level 3
  and 5, and 3 random seeds: always fused with a `_gemm_mha_v2` kernel (the name differs between cases), 3 of 3 builds wrong.
- Correct with 2040 tokens: nothing is fused there (documented INT8 limit `S <= 512`).
- Still wrong when the value projection itself is FP16 and only the attention has Q/DQ. Correct when V is a network input.
- Without Q/DQ on the attention MatMuls (our workaround in the full model), this small graph is fused as `_gemm_mha_v1`
  FP16 and is wrong as well; in the full model that workaround gave correct results.
- In 10.16.1 every INT8 case above is correct. Two FP16 cases are wrong in 10.16.1 too: K = Transpose of a network input,
  and K = Reshape + Transpose of a projection (same `_gemm_mha_v2` kernel names as in 11.5).

**Observation vs. inference.** Observed: the wrong 11.5 INT8 output matches, to 0.0265, the attention computed with V
stored as `[B*H, N, D]` and read back as if it were stored as `[N, B*H, D]` (the layout before the `Transpose`). The script
tries every single wrong reading of V or K (stored in one axis order, read in another); apart from equivalent descriptions
of this same reading, the next closest is 1.35 away. In the 5-node FP16 case the output matches, to 0.0034, K stored as
`[B*H, D, N]` and read as `[B*H, N, D]` (next closest 1.40). Inferred, not verified: the fused kernel reads the operand with the
strides of the untransposed tensor, which fits the description in this issue ("the permutation applied to the shape but not
to the strides"). We have no insight into the kernels.

Q/DQ placement follows the INT8 attention fusion pattern of the Fused Attention documentation: Q/DQ on query, on key^T, on
the softmax output and on value (after the `Transpose`), plus an output Q/DQ (here after the output `Transpose` +
`Reshape`). Head size 32 and 400 tokens are inside the documented INT8 limits (H in {16, 32, 64}, S <= 512, SM75 to SM90).
So the pattern looks supported and the result is silently wrong; TensorRT prints no warning.

**Workaround** that we use: keep the two attention MatMuls out of INT8 (no Q/DQ on their inputs), or expose the value
tensor as an extra network output. In our full model this gives correct results; in the small reproducer the FP16 path is
wrong too (see above), so the workaround depends on the surrounding graph.

## Environment

**TensorRT Version**: 11.5.0.63 (pip `tensorrt-cu13`); for comparison 10.16.1.11 (pip `tensorrt-cu12`)

**NVIDIA GPU**: GeForce RTX 4080 (compute capability 8.9)

**NVIDIA Driver Version**: 621.47 (Windows driver, used through WSL2)

**CUDA Version**: runtime 13.5 in the 11.5 environment, 12.9 in the 10.16 environment (as reported by `cudaRuntimeGetVersion` from cuda-bindings 13.5.1 and 12.9.11); driver API 13.5

**CUDNN Version**: not used

**Operating System**: Windows 11 with WSL2, Ubuntu 24.04.1 LTS (kernel 6.18.33.2-microsoft-standard-WSL2)

**Python Version**: 3.11.9

**Other libraries**: ONNX 1.21.0, ONNX Runtime 1.30.0, NumPy 2.4.6. The model in which we first saw the problem was quantized with TensorRT Model Optimizer (ModelOpt) 0.49.0; the reproducer writes its Q/DQ nodes itself and does not use ModelOpt.

**Container**: none

## Relevant Files

- `nv_mha_repro.py` (18,113 bytes): builds the ONNX model from random weights, builds the engines, compares with ONNX Runtime and NumPy, prints the fused kernel names and the closest wrong reading.
- `requirements.txt` (204 bytes)
- `int8_self_attention_random.onnx` (134,319 bytes): the default INT8 case (23 nodes), written by the script.
- `fp16_attention_5node.onnx` (470 bytes): the 5-node FP16 case.
- `output_tensorrt_11.5.0.63.txt` (1,154 bytes), `output_tensorrt_10.16.1.11.txt` (674 bytes), `output_tensorrt_11.5.0.63_fp16_no_qdq.txt` (503 bytes): script output.

## Steps To Reproduce

```
pip install -r requirements.txt
python nv_mha_repro.py --builds 3                                  # INT8, 23 nodes: WRONG in 11.5.0.63, ok in 10.16.1.11
python nv_mha_repro.py --builds 3 --value-source input             # V as a network input: ok
python nv_mha_repro.py --builds 3 --qdq none --value-source input  # plain FP16, 5 nodes: WRONG in 11.5.0.63
python nv_mha_repro.py --tokens 2040                               # not fused: ok
python nv_mha_repro.py --save-onnx model.onnx --builds 0           # write the model only
polygraphy run int8_self_attention_random.onnx --trt --onnxrt      # independent check
```

Expected: error against NumPy and ONNX Runtime of a few hundredths, as with 10.16.1.11.
Actual: about 1.41 in 11.5.0.63, with no warning or error during build or inference.

**Have you tried [the latest release](https://developer.nvidia.com/tensorrt)?**: Yes, 11.5.0.63. The INT8 case is correct in 10.16.1.11 (latest 10.x).

**Can this model run on other frameworks?** Yes. ONNX Runtime 1.30.0 (CPU, graph optimizations off) agrees with a NumPy float64 evaluation of the same Q/DQ graph to 0.0035.
