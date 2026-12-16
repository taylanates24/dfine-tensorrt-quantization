"""Diagnostic: what grows between the first and later repeats in gpu_mem_mb of TensorRT runs?

Follows latency.py step by step in a new process and reads, at each step, the cudaMemGetInfo difference and the part
held by torch's allocator. The rest belongs to TensorRT, the driver and CUDA libraries.
"""

import argparse
import json

import torch
from PIL import Image

from common import COCO_DIR, RESULTS_DIR, base_row, now
from latency import cuda_used_mb
from pipeline import add_backend_args, engine_fields, engine_info, make_backend, postprocess, preprocess


def main():
    p = argparse.ArgumentParser()
    add_backend_args(p)
    args = p.parse_args()
    engine_fields(args)
    imgs = [Image.open(f).convert("RGB") for f in sorted((COCO_DIR / "val2017").glob("*.jpg"))[:64]]
    tensors = [preprocess(i)[None].cuda() for i in imgs]
    reserved = lambda: torch.cuda.memory_reserved() / 2**20
    mem0, res0, steps = cuda_used_mb(), reserved(), []

    def step(name):
        total, held = cuda_used_mb() - mem0, reserved() - res0
        steps.append({"step": name, "cudaMemGetInfo_delta_mib": total, "torch_reserved_delta_mib": held,
                      "outside_torch_mib": total - held})
        print(steps[-1], flush=True)

    with torch.inference_mode():
        backend = make_backend(args)
        step("engine loaded")
        for x in tensors:
            backend(x)
        step("after model-only")
        for img in imgs:
            x = preprocess(img)[None].cuda()
            out = backend(x)
            step("e2e: upload and engine") if img is imgs[0] else None
            out = postprocess(*out, torch.tensor([img.size], device="cuda"))
            step("e2e: first post-processing") if img is imgs[0] else None
            [t.cpu() for t in out]
        step("after end-to-end")
        for x in tensors:
            backend(x)
        step("after second model-only")
        del x, out
        torch.cuda.empty_cache()
        step("after empty_cache")
    tag = engine_info(args)["tag"] if args.backend == "tensorrt" else "torch"
    path = RESULTS_DIR / f"memory_growth_{args.experiment}_{args.precision}_{tag}.json"
    path.write_text(json.dumps({"date": now().isoformat(timespec="seconds"), "repo_commit": base_row()["repo_commit"],
                                "engine": args.engine, "rows": steps}, indent=1) + "\n")


if __name__ == "__main__":
    main()
