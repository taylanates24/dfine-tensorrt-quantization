"""Write results/D2_mha_repro/README.md from result.json."""

import json

from common import RESULTS_DIR

D = RESULTS_DIR / "D2_mha_repro"
r = json.loads((D / "result.json").read_text())
rows = "\n".join(f"| {k} | {v['error']:.4f} | `{', '.join(v['attention_kernels'])}` |" for k, v in r["engines"].items())


def value_input(name):
    x = next(x for x in r["engines"][name]["layers"] if "mha" in x["name"])
    return x["inputs"][2][3]


tests = r["memory_order_tests"]
best = tests[0]
other = next(t for t in tests if t["error_of_faulty_engine_against_this"] > 2 * best["error_of_faulty_engine_against_this"])
(D / "README.md").write_text(f"""# Wrong result of a fused INT8 self-attention in TensorRT {r['tensorrt']}

Kept for the project, not sent anywhere. GPU: {r['gpu']}. Everything below comes from `result.json`.

`int8_self_attention.onnx` is one self-attention of D-FINE-M's encoder, cut from the Q/DQ model: an INT8 value projection
(MatMul, Add), the split into 8 heads (Reshape, Transpose), Q/DQ on query, key, value and the softmax output, the two
attention MatMuls and the output Q/DQ. `inputs.npz` holds the inputs for one val2017 image.

```
python run_repro.py
```

| TensorRT engine | Error against ONNX Runtime (relative L2) | Attention kernel |
|---|---:|---|
{rows}

- **as is:** the faulty case. TensorRT fuses MatMul, Softmax and MatMul into one `_gemm_mha_v2` kernel.
- **value exposed:** the value tensor after its Q/DQ is also an engine output. Nothing else changes.
- **value from outside:** the value projection is not part of the engine.

The kernel names are generated, so the number after `_gemm_mha_v2_` differs between models and shapes. In the full D2
engines and in larger cuts the faulty kernels have other numbers.

## What goes wrong

Measured, from the layer dump: the kernel gets the value tensor in another memory format.

- as is: `{value_input('as is')}`
- value exposed: `{value_input('value exposed')}`

Measured, by calculation in NumPy: the faulty output is the attention with the value tensor written in the order
{tuple(best['written_as'])} and read in the order {tuple(best['read_as'])} (difference {best['error_of_faulty_engine_against_this']:.4f}; the next different
order is at {other['error_of_faulty_engine_against_this']:.4f}). The norm of the faulty output is smaller, so the usual rounding difference between the runtimes is
a larger share of it.

Inferred: a separate layer already transposes tokens and heads, and the fused kernel reads the tensor as if that had not
happened. TensorRT is closed source, so this could not be checked in the code.

## What avoids it

- No Q/DQ on the second attention MatMul, or on both (`nodes_to_exclude` in ModelOpt). Used in D2.
- Making the value tensor an engine output.
- FP32 instead of FP16 Q/DQ scales does **not** help.
""")
print((D / "README.md").read_text())
