# Wrong result of a fused INT8 self-attention in TensorRT 11.5.0.63

Kept for the project, not sent anywhere. GPU: NVIDIA GeForce RTX 4080. Everything below comes from `result.json`.

`int8_self_attention.onnx` is one self-attention of D-FINE-M's encoder, cut from the Q/DQ model: an INT8 value projection
(MatMul, Add), the split into 8 heads (Reshape, Transpose), Q/DQ on query, key, value and the softmax output, the two
attention MatMuls and the output Q/DQ. `inputs.npz` holds the inputs for one val2017 image.

```
python run_repro.py
```

| TensorRT engine | Error against ONNX Runtime (relative L2) | Attention kernel |
|---|---:|---|
| as is | 1.0598 | `_gemm_mha_v2_0xeb79a57967a4882ad20979e2b8e5406e` |
| value exposed | 0.0336 | `_gemm_mha_v2_0xc88ece2d3b7def304262a845174f6a72` |
| value from outside | 0.0273 | `_gemm_mha_v2_0xc88ece2d3b7def304262a845174f6a72` |

- **as is:** the faulty case. TensorRT fuses MatMul, Softmax and MatMul into one `_gemm_mha_v2` kernel.
- **value exposed:** the value tensor after its Q/DQ is also an engine output. Nothing else changes.
- **value from outside:** the value projection is not part of the engine.

The kernel names are generated, so the number after `_gemm_mha_v2_` differs between models and shapes. In the full D2
engines and in larger cuts the faulty kernels have other numbers.

## What goes wrong

Measured, from the layer dump: the kernel gets the value tensor in another memory format.

- as is: `(Linear) Row major linear format`
- value exposed: `(Arbitrary) Format with stride order = [1,2,0]`

Measured, by calculation in NumPy: the faulty output is the attention with the value tensor written in the order
('head', 'token', 'channel') and read in the order ('token', 'head', 'channel') (difference 0.0851; the next different
order is at 1.0699). The norm of the faulty output is smaller, so the usual rounding difference between the runtimes is
a larger share of it.

Inferred: a separate layer already transposes tokens and heads, and the fused kernel reads the tensor as if that had not
happened. TensorRT is closed source, so this could not be checked in the code.

## What avoids it

- No Q/DQ on the second attention MatMul, or on both (`nodes_to_exclude` in ModelOpt). Used in D2.
- Making the value tensor an engine output.
- FP32 instead of FP16 Q/DQ scales does **not** help.
