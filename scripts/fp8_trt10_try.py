"""One build attempt of a Q/DQ ONNX model as a strongly typed network, no engine kept, no result row.

Used for the FP8+INT8 configurations: TensorRT 11.5 refuses them on the RTX 4080 ("INT8 and FP8 mixed precision is allowed
only when building network with kSTRONGLY_TYPED mode on Blackwell+ platforms"). Run with any TensorRT environment; the
output is the builder's error text and the version.
"""

import sys

import tensorrt as trt

path = sys.argv[1]
logger = trt.Logger(trt.Logger.ERROR)
builder = trt.Builder(logger)
flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if trt.__version__.startswith("10.") else 0
network = builder.create_network(flags)
parser = trt.OnnxParser(network, logger)
if not parser.parse(open(path, "rb").read()):
    raise SystemExit("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
config = builder.create_builder_config()
plan = builder.build_serialized_network(network, config)
print("tensorrt", trt.__version__, "strongly typed", network.get_flag(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED),
      "build", "OK" if plan is not None else "FAILED")
