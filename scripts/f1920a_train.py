"""F1920a: short fine-tune runs of D-FINE-M at 1920x1088 with upstream D-FINE's components, and the memory and speed probes.

The model, criterion, optimizer (AdamW with upstream's parameter groups), learning-rate warmup, EMA, GradScaler, dataset
and collate function are built by upstream's YAMLConfig from configs/f1920/dfine_m_1920_finetune.yml. The iteration is
upstream's train_one_epoch (src/solver/det_engine.py) step for step: autocast forward, criterion in FP32, scaled backward,
unscale, clip_grad_norm 0.1, scaler step and update, zero_grad, EMA update, warmup step. It runs for a fixed number of
iterations instead of epochs, and records the time of each iteration, the part spent waiting for the data loader, the
losses and the GPU memory.

Starting weights: data/weights/dfine_m_coco.pth (EMA weights, as everywhere since D0). decoder.anchors and
decoder.valid_mask depend on the input size; they are built for 1088 x 1920 and not loaded (as scripts/d2b_run.py).

Variants: A = decoder trains, encoder frozen as well (parameters without gradient, kept in eval mode); B = encoder and
decoder train. The backbone is frozen by the configuration in both. A digest of the frozen parts (every parameter and
buffer, so BatchNorm statistics included) is taken before the first and after the last iteration.

Data order: a torch.Generator seeded with --seed shuffles the data set, every worker is seeded from it, and Python,
NumPy and torch are seeded in the main process, so two runs with the same seed see the same images in the same order.

  train   one run. Rows in results/F1920a_train.jsonl, losses per iteration in results/F1920a_loss_<run_id>.csv,
          weights (model and EMA) in checkpoints/F1920/<run_id>.pth with --save
  probe   the largest batch that fits: train runs of --probe-iters iterations with growing batch, each in a new process,
          rows in results/F1920a_mem.jsonl. A batch fits if it runs without an out-of-memory error and the GPU memory
          reserved by torch stays below the device's total (no spill into shared system memory)
"""

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import RESULTS_DIR, ROOT, base_row, now, repo_commit

sys.path.insert(0, str(ROOT / "third_party" / "D-FINE"))

CONFIG = ROOT / "configs" / "f1920" / "dfine_m_1920_finetune.yml"
WEIGHTS = ROOT / "data" / "weights" / "dfine_m_coco.pth"
OUT = ROOT / "checkpoints" / "F1920"
SIZE_KEYS = ("decoder.anchors", "decoder.valid_mask")


def load_weights(model, path):
    """Upstream's checkpoint layout: EMA weights if present. Size-dependent buffers are kept as built for this size."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
    own = model.state_dict()
    drop = [k for k, v in state.items() if k in own and own[k].shape != v.shape]
    if set(drop) - set(SIZE_KEYS):
        raise SystemExit(f"weights of another size: {drop}")
    result = model.load_state_dict({k: v for k, v in state.items() if k not in drop}, strict=False)
    extra = [k for k in result.missing_keys if k not in SIZE_KEYS and not k.endswith("num_batches_tracked")]
    if extra or result.unexpected_keys:
        raise SystemExit(f"checkpoint does not fit: missing {extra}, unexpected {result.unexpected_keys}")
    return drop


def digest(module):
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def train(args):
    from src.core import YAMLConfig

    seed_all(args.seed)
    cfg = YAMLConfig(str(CONFIG))
    model = cfg.model
    dropped = load_weights(model, args.weights)
    if args.variant == "A":
        for p in model.encoder.parameters():
            p.requires_grad = False
    model = model.cuda()
    frozen = {"backbone": model.backbone} | ({"encoder": model.encoder} if args.variant == "A" else {})
    before = {k: digest(m) for k, m in frozen.items()}
    decoder_before = digest(model.decoder)
    criterion = cfg.criterion.cuda()
    optimizer = cfg.optimizer  # built now, after the freeze: only parameters that require gradients
    warmup = cfg.lr_warmup_scheduler
    ema = cfg.ema
    scaler = cfg.scaler
    collate = cfg.train_dataloader.collate_fn
    dataset = cfg.train_dataloader.dataset
    gen = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch, shuffle=True, generator=gen, num_workers=args.workers,
                                         collate_fn=collate, drop_last=True, worker_init_fn=seed_worker,
                                         persistent_workers=args.workers > 0)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    run_id = f"F1920a_{args.tag or 'train'}_{args.variant}_bs{args.batch}_w{args.workers}_{now():%Y%m%d-%H%M%S}"
    torch.cuda.reset_peak_memory_stats()
    free_min = torch.cuda.mem_get_info()[0]
    total_mem = torch.cuda.mem_get_info()[1]
    model.train()
    criterion.train()
    if args.variant == "A":
        model.encoder.eval()
    rows, it = [], iter(loader)
    oom = None
    t_start = time.perf_counter()
    try:
        for i in range(args.iters):
            t0 = time.perf_counter()
            samples, targets = next(it)
            t_data = time.perf_counter() - t0
            samples = samples.cuda()
            targets = [{k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]
            metas = dict(epoch=0, step=i, global_step=i, epoch_step=len(loader))
            with torch.autocast(device_type="cuda", cache_enabled=True):
                outputs = model(samples, targets=targets)
            with torch.autocast(device_type="cuda", enabled=False):
                loss_dict = criterion(outputs, targets, **metas)
            loss = sum(loss_dict.values())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.yaml_cfg["clip_max_norm"])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            ema.update(model)
            warmup.step()
            torch.cuda.synchronize()
            t_iter = time.perf_counter() - t0
            free_min = min(free_min, torch.cuda.mem_get_info()[0])
            value = float(loss)
            rows.append({"iter": i, "ms": t_iter * 1000, "data_ms": t_data * 1000, "lr": optimizer.param_groups[-1]["lr"],
                         "loss": value, **{k: float(v) for k, v in loss_dict.items()}})
            if not np.isfinite(value):
                raise SystemExit(f"loss is {value} at iteration {i}")
            if i % 50 == 0 or i == args.iters - 1:
                print(f"iter {i} loss {value:.3f} ms {t_iter * 1000:.0f} data {t_data * 1000:.0f} "
                      f"reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)
    except torch.cuda.OutOfMemoryError as e:
        oom = str(e).splitlines()[0]
        print("out of memory:", oom, flush=True)
    wall = time.perf_counter() - t_start
    after = {k: digest(m) for k, m in frozen.items()}
    skip = min(args.skip, max(len(rows) - 1, 0))
    timed = rows[skip:]
    peak_reserved = torch.cuda.max_memory_reserved()
    row = {"run_id": run_id, "date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "experiment": "F1920a",
           "kind": args.tag or "train", "variant": args.variant, "batch": args.batch, "workers": args.workers, "seed": args.seed,
           "iters_asked": args.iters, "iters_done": len(rows), "out_of_memory": oom, "config": str(CONFIG.relative_to(ROOT)),
           "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(), "weights": os.path.relpath(args.weights, ROOT),
           "weights_not_loaded": dropped, "trainable_parameters": trainable,
           "frozen_digest_before": before, "frozen_digest_after": after, "frozen_unchanged": before == after,
           "decoder_changed": digest(model.decoder) != decoder_before,
           "timing_skips_first_iters": skip, "timed_iters": len(timed),
           "iter_median_ms": float(np.median([r["ms"] for r in timed])) if timed else None,
           "iter_mean_ms": float(np.mean([r["ms"] for r in timed])) if timed else None,
           "data_wait_median_ms": float(np.median([r["data_ms"] for r in timed])) if timed else None,
           "data_wait_share": float(sum(r["data_ms"] for r in timed) / sum(r["ms"] for r in timed)) if timed else None,
           "images_per_s": float(args.batch * len(timed) / sum(r["ms"] for r in timed) * 1000) if timed else None,
           "wall_s": wall, "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30, "peak_reserved_gib": peak_reserved / 2**30,
           "device_total_gib": total_mem / 2**30, "device_free_min_gib": free_min / 2**30,
           "fits": oom is None and peak_reserved < total_mem, "train_images": len(dataset), "iters_per_epoch": len(loader),
           "amp": True, "ema": cfg.yaml_cfg["ema"], "clip_max_norm": cfg.yaml_cfg["clip_max_norm"],
           "lr": [g["lr"] for g in optimizer.param_groups], "warmup_iters": cfg.yaml_cfg["lr_warmup_scheduler"]["warmup_duration"],
           "torch": torch.__version__, "gpu": base_row()["gpu"], "status": "valid", "note": args.note}
    if args.save and oom is None:
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"{run_id}.pth"
        torch.save({"model": model.state_dict(), "ema": {"module": ema.module.state_dict(), "updates": ema.updates},
                    "run_id": run_id}, path)
        row["checkpoint"] = str(path.relative_to(ROOT))
    out = RESULTS_DIR / f"F1920a_{'mem' if args.tag == 'probe' else 'train'}.jsonl"
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")
    if rows:
        with open(RESULTS_DIR / f"F1920a_loss_{run_id}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(json.dumps({k: row[k] for k in ("run_id", "iters_done", "out_of_memory", "iter_median_ms", "data_wait_share", "images_per_s",
                                           "peak_reserved_gib", "device_free_min_gib", "fits", "frozen_unchanged", "decoder_changed")}))


def probe(args):
    for batch in args.batches:
        cmd = [sys.executable, "scripts/f1920a_train.py", "train", "--variant", args.variant, "--batch", str(batch),
               "--workers", str(args.workers), "--iters", str(args.probe_iters), "--skip", str(args.skip), "--tag", "probe",
               "--note", f"memory probe, batch {batch}"]
        print(now().strftime("%H:%M:%S"), " ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, cwd=ROOT, env=os.environ | {"PYTHONNOUSERSITE": "1"})
        rows = [json.loads(x) for x in open(RESULTS_DIR / "F1920a_mem.jsonl")]
        if not rows or rows[-1]["batch"] != batch or not rows[-1]["fits"]:
            print("does not fit:", batch)
            break


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "probe"])
    p.add_argument("--variant", choices=["A", "B"], default="B")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--batches", type=int, nargs="+", default=[2, 4, 6, 8, 10, 12, 16])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--probe-iters", type=int, default=30)
    p.add_argument("--skip", type=int, default=20, help="first iterations left out of the timing")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weights", default=str(WEIGHTS))
    p.add_argument("--tag", default="")
    p.add_argument("--save", action="store_true")
    p.add_argument("--note", default="")
    args = p.parse_args()
    {"train": train, "probe": probe}[args.cmd](args)


if __name__ == "__main__":
    main()
