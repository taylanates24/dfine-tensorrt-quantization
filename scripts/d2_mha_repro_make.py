"""Cut the smallest part of the D2 model that shows TensorRT's wrong INT8 attention into results/D2_mha_repro/.

One self-attention of the encoder: value projection (INT8 MatMul + Add), split into 8 heads, Q/DQ, the two attention
MatMuls with Softmax between them, output Q/DQ. Query and key come in directly. Inputs are ONNX Runtime's values for one
val2017 image. Shape arithmetic is folded, so every shape in the file is fixed.
"""

import numpy as np
import onnx
import onnxslim
from onnx.utils import Extractor

from common import RESULTS_DIR
from d2_teshis_layers import add_outputs, images, load, ort_runner

A = "/model/encoder/encoder.0/layers.0/self_attn/"
OUT = RESULTS_DIR / "D2_mha_repro"
NAMES = {A + "Mul_1_output_0": "query", A + "Transpose_4_output_0": "key", A + "Transpose_1_output_0": "value_in"}
OUTPUT = A + "Reshape_3_output_0_DequantizeLinear_Output"


def main():
    model = load("engines/D2_onnx/dfine-m_int8_entropy-n500.onnx")
    cuts = [*NAMES, A + "Transpose_output_0"]  # the last one only feeds shape arithmetic
    with ort_runner(add_outputs(model, cuts)) as r:
        values = {k: v.copy() for k, v in r.infer(images(1)[0]).items() if k in cuts}
    part = Extractor(model).extract_model(cuts, [OUTPUT])
    for i in part.graph.input:
        del i.type.tensor_type.shape.dim[:]
        i.type.tensor_type.shape.dim.extend(onnx.TensorShapeProto.Dimension(dim_value=d) for d in values[i.name].shape)
    del part.graph.value_info[:]
    # only constant folding and dead code, fusion off, so the Q/DQ structure stays as it is
    part = onnxslim.slim(part, skip_fusion_patterns=list(onnxslim.get_fusion_patterns()) if hasattr(onnxslim, "get_fusion_patterns") else None)
    used = {t for n in part.graph.node for t in n.input}
    for i in [i for i in part.graph.input if i.name not in used]:
        part.graph.input.remove(i)
    short = lambda t: NAMES.get(t, "output" if t == OUTPUT else t.replace(A, ""))
    for n in part.graph.node:
        n.name = n.name.replace(A, "")
        n.input[:] = [short(t) for t in n.input]
        n.output[:] = [short(t) for t in n.output]
    for x in [*part.graph.input, *part.graph.output, *part.graph.initializer, *part.graph.value_info]:
        x.name = short(x.name)
    part.graph.name = "int8_self_attention"
    del part.metadata_props[:]
    onnx.checker.check_model(part, full_check=True)
    OUT.mkdir(exist_ok=True)
    onnx.save(part, str(OUT / "int8_self_attention.onnx"))
    np.savez_compressed(OUT / "inputs.npz", **{NAMES[k]: v for k, v in values.items() if k in NAMES})
    for n in part.graph.node:
        print(n.op_type, n.name, list(n.input), "->", list(n.output))
    print([(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in [*part.graph.input, *part.graph.output]])


if __name__ == "__main__":
    main()
