"""U1 step 7 ("fused"): the graph step of u1_run.py with the GPU pre-processing as one CUDA kernel.

u1_run.GpuPre.pre_gpu runs Pillow's bilinear resample in several torch operations (int32 copy, three row gathers with
multiply-adds, shift and clamp, table lookup, HWC -> CHW copy). Here one kernel does all of it: for every output pixel and
channel it adds the weighted source rows in Pillow's integer arithmetic (u1_run.pil_bilinear_coeffs), shifts, clamps and
writes lut[value] (the same CPU-made table) straight into the engine's CHW input. The arithmetic is the same, so the input
stays bit for bit b0's; `check` verifies it. The kernel is compiled with CuPy (NVRTC) and launched on the step's stream, so
it is captured into the graph like the other work. Everything else is u1_run.Graph.

  python scripts/u1_fused.py measure --step fused --engine ...   as u1_run.py measure, rows in results/U1.jsonl
  python scripts/u1_fused.py check --precision int8              fused against b0 on the 200 frames, results/U1_check.jsonl
  python scripts/u1_fused.py round                               measure for build 1, 2, 3 and both precisions
"""

import sys

import torch

import u1_run
from u1_run import FRAME_W, HEIGHT, PRECISION_BITS

SOURCE = r"""
extern "C" __global__ void pre(const unsigned char* src, const long long* rows, const int* weights, const float* lut,
                               float* out, int height, int width, int taps) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;
    if (x >= width) return;
    for (int c = 0; c < 3; c++) {
        int acc = 1 << (PRECISION_BITS - 1);
        for (int k = 0; k < taps; k++)
            acc += weights[y * taps + k] * (int)src[(rows[y * taps + k] * width + x) * 3 + c];
        acc >>= PRECISION_BITS;
        acc = acc < 0 ? 0 : (acc > 255 ? 255 : acc);
        out[((long long)c * height + y) * width + x] = lut[acc];
    }
}
""".replace("PRECISION_BITS", str(PRECISION_BITS))


class GraphFused(u1_run.Graph):
    THREADS = 256

    def __init__(self, path, capture_mode="global"):
        import cupy

        self.cupy = cupy
        self.kernel = cupy.RawKernel(SOURCE, "pre")
        self.taps = None
        super().__init__(path, capture_mode)

    def pre_gpu(self):
        cp = self.cupy
        if self.taps is None:
            self.rows = self.rows.contiguous()
            self.weights = self.weights.contiguous()
            self.taps = self.rows.shape[1]
            self.args = (cp.asarray(self.u8_gpu), cp.asarray(self.rows), cp.asarray(self.weights), cp.asarray(self.lut),
                         cp.asarray(self.eng.x), cp.int32(HEIGHT), cp.int32(FRAME_W), cp.int32(self.taps))
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
        grid = ((FRAME_W + self.THREADS - 1) // self.THREADS, HEIGHT)
        self.kernel(grid, (self.THREADS,), self.args, stream=stream)


def main():
    u1_run.CLASSES["fused"] = GraphFused
    if "check" in sys.argv:
        u1_run.STEPS = ("b0", "fused")  # check compares every step of STEPS[1:] with b0
    else:
        u1_run.STEPS = (*u1_run.STEPS, "fused")
    if "round" in sys.argv and "--steps" not in sys.argv:
        sys.argv += ["--steps", "fused"]
    # round starts u1_run.py for each measurement; it must start this file instead
    original = u1_run.subprocess.run

    def run(cmd, **kw):
        cmd = [c.replace("scripts/u1_run.py", "scripts/u1_fused.py") for c in cmd]
        return original(cmd, **kw)

    u1_run.subprocess.run = run
    u1_run.main()


if __name__ == "__main__":
    main()
