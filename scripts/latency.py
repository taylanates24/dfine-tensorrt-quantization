"""Latency for any backend, following docs/protocol.md.

Model-only: a CUDA input tensor is ready, time covers the backend call.
End-to-end: a decoded PIL image is in RAM, time covers pre-processing, upload, the backend call,
post-processing and the copy of the results to the CPU. JPEG decoding is not included.
Each repeat is written as its own results row, with the GPU clock, temperature and power at its start
and end in the note.

GPU memory: the cudaMemGetInfo difference defined in docs/protocol.md. The first reading is taken with
the input tensors already on the GPU and before the backend is loaded, the second right after the timed
model-only inferences of each repeat.
"""

import argparse
import time

import numpy as np
import torch
from PIL import Image

from common import COCO_DIR, RESULTS_DIR, append_result, base_row, gpu_state, make_run_id, nvml_state
from pipeline import add_backend_args, backend_note, make_backend, postprocess, preprocess


def cuda_used_mb():
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


def timed(fn, inputs, warmup, iters):
    """Synchronized wall time of fn over the inputs, in ms."""
    out = np.empty(iters)
    for i in range(warmup + iters):
        x = inputs[i % len(inputs)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(x)
        torch.cuda.synchronize()
        if i >= warmup:
            out[i - warmup] = (time.perf_counter() - t0) * 1000
    return out


def main():
    p = argparse.ArgumentParser()
    add_backend_args(p)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--images", type=int, default=64, help="distinct val images to cycle through")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if args.iters < 1000 or args.repeats < 3:
        raise SystemExit("protocol needs at least 1000 timed inferences and 3 repeats")

    idle = gpu_state()
    print("GPU before start:", idle)
    if idle and int(idle["util_pct"]) > 10:
        raise SystemExit("GPU is busy")

    files = sorted((COCO_DIR / "val2017").glob("*.jpg"))[: args.images]
    pil = [Image.open(f).convert("RGB") for f in files]
    batches = [[pil[(i + j) % len(pil)] for j in range(args.batch)] for i in range(len(pil))]
    tensors = [torch.stack([preprocess(x) for x in b]).cuda() for b in batches]
    mem_before = cuda_used_mb()
    backend = make_backend(args)

    def e2e(batch):
        x = torch.stack([preprocess(img) for img in batch]).cuda()
        sizes = torch.tensor([img.size for img in batch], device="cuda")
        return [t.cpu() for t in postprocess(*backend(x), sizes)]

    group = make_run_id(args.experiment, args.model, args.precision, f"{args.backend}-latency")
    with torch.inference_mode():
        for r in range(1, args.repeats + 1):
            start = nvml_state()
            m = timed(backend, tensors, args.warmup, args.iters)
            mem = cuda_used_mb() - mem_before
            e = timed(e2e, batches, args.warmup, args.iters)
            end = nvml_state()
            row = base_row()
            row.update(
                run_id=f"{group}_r{r}", experiment=args.experiment, model=args.model,
                precision=args.precision, tf32=args.tf32, batch=args.batch,
                lat_model_median_ms=float(np.median(m)), lat_model_p95_ms=float(np.percentile(m, 95)),
                lat_e2e_median_ms=float(np.median(e)), lat_e2e_p95_ms=float(np.percentile(e, 95)),
                throughput=1000 * args.batch / float(np.mean(m)),
                gpu_mem_mb=mem, gpu_mem_method="cudaMemGetInfo_delta",
                note=(
                    f"repeat {r}/{args.repeats}, warmup {args.warmup}, iters {args.iters}, "
                    f"{len(pil)} val images, throughput from mean model-only time, "
                    f"GPU before start {idle}, repeat start {start}, repeat end {end}. {backend_note(args)}{args.note}"
                ).strip(),
            )
            append_result(row, args.out or RESULTS_DIR / f"{args.experiment}.jsonl")
            print(row["run_id"], {k: round(v, 3) for k, v in row.items() if k.startswith("lat_")})


if __name__ == "__main__":
    main()
