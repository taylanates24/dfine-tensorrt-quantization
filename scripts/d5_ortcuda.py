# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5: ONNX Runtime with the CUDA provider for the YOLO26m scripts of .condaenv-yolo.

.condaenv-yolo has OpenCV, which YOLO26m's pre-processing needs, and only the CPU build of ONNX Runtime; the main
environment (.condaenv) has onnxruntime-gpu and no OpenCV. Taylan's decision of 2026-12-17: the D5 ONNX Runtime
references run with the CUDA provider, as d2_diag.py. So the YOLO scripts keep pre- and post-processing in their own
process and send each input tensor to a worker in the main environment, which runs the session and sends the outputs back.

Session settings, those of d2_diag.py: ort.preload_dlls(), graph optimizations off (so Q/DQ runs as quantize and
dequantize), providers CUDA then CPU, the provider options at their defaults. The worker stops if the session did not
get the CUDA provider. The providers and their options are recorded (OrtCuda.info).

  client  OrtCuda(model)(x) -> list of numpy outputs     (.condaenv-yolo, under the GPU lock)
  worker  python scripts/d5_ortcuda.py <model.onnx>      (main environment, started by the client)
Framing on the pipes: each array as its .npy bytes (numpy.save), preceded by their length as 8 bytes, little endian; a
reply is the number of outputs as such an array, then the outputs.
"""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

PY_MAIN = Path.home() / "projects/dfine-tensorrt-quantization/.condaenv/bin/python"


def send(f, a):
    b = io.BytesIO()
    np.save(b, a, allow_pickle=False)
    f.write(len(b.getvalue()).to_bytes(8, "little") + b.getvalue())


def recv(f):
    def exact(n):
        out = f.read(n)
        if len(out) != n:
            raise EOFError("ONNX Runtime worker pipe closed")
        return out
    return np.load(io.BytesIO(exact(int.from_bytes(exact(8), "little"))), allow_pickle=False)


class OrtCuda:
    def __init__(self, model):
        self.p = subprocess.Popen([str(PY_MAIN), "-u", str(Path(__file__).resolve()), str(model)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        line = self.p.stdout.readline()
        if not line:
            raise SystemExit(f"ONNX Runtime worker for {model} did not start (exit {self.p.wait()})")
        self.info = json.loads(line)
        self.input_name, self.input_type = self.info["input_name"], self.info["input_type"]
        self.dtype = np.float16 if self.input_type == "tensor(float16)" else np.float32

    def __call__(self, x):
        send(self.p.stdin, np.ascontiguousarray(np.asarray(x, dtype=self.dtype)))
        self.p.stdin.flush()
        n = int(recv(self.p.stdout)[0])
        return [recv(self.p.stdout) for _ in range(n)]

    def describe(self):
        i = self.info
        return (f"onnxruntime {i['version']}, providers {i['providers']} (CUDA options: device_id {i['cuda'].get('device_id')}, "
                f"use_tf32 {i['cuda'].get('use_tf32')}), graph optimizations off, input {self.input_type}")

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            self.p.wait()


def worker(model):
    # the protocol gets its own copy of stdout; anything a library prints goes to stderr
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    import onnxruntime as ort

    ort.preload_dlls()
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    s = ort.InferenceSession(model, so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    if s.get_providers()[0] != "CUDAExecutionProvider":
        raise SystemExit(f"no CUDA provider: {s.get_providers()}")
    inp = s.get_inputs()[0]
    opts = s.get_provider_options()
    out.write((json.dumps({"version": ort.__version__, "providers": s.get_providers(), "cuda": opts.get("CUDAExecutionProvider", {}),
                           "input_name": inp.name, "input_type": inp.type}) + "\n").encode())
    out.flush()
    src = sys.stdin.buffer
    while src.peek(1):
        ys = s.run(None, {inp.name: recv(src)})
        send(out, np.array([len(ys)], dtype=np.int64))
        for y in ys:
            send(out, y)
        out.flush()


if __name__ == "__main__":
    worker(sys.argv[1])
