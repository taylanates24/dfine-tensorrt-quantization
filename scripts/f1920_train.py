"""F1920b: long fine-tune of D-FINE-M at 1920x1088 in resumable chunks, with upstream D-FINE's components.

The training step is F1920a's (scripts/f1920a_train.py, upstream's train_one_epoch step for step). What is new:

Data order that does not depend on the process: for epoch e the order is torch.randperm(N) from a generator seeded with
seed + e, cut into batches of --batch (drop_last). A chunk starts at a position inside this order. The random
augmentations (RandomPhotometricDistort, RandomZoomOut, RandomIoUCrop, RandomHorizontalFlip) of each sample are drawn
after seeding Python, NumPy and torch with a number made from (seed, epoch, position of the sample in the epoch), so a
sample gets the same augmentation whichever worker loads it and whether or not the run was resumed. The COCO image ids
of every iteration are written to the per-iteration record.

Checkpoint (one file per chunk, checkpoints/F1920/<stage>/iter_<n>.pth): model, EMA (weights and update count),
optimizer, GradScaler, warmup and LR scheduler states, global iteration, epoch and position in the epoch, the seed, and
the Python, NumPy, torch and CUDA random states. The layout keeps upstream's "ema": {"module": ...}, so f1920a_eval.py
reads the EMA weights.

Stages:
  step1  configs/f1920/dfine_m_1920_finetune.yml, variant A of F1920a: decoder trains; backbone frozen by the
         configuration, encoder frozen here (no gradients, eval mode)
  step2  configs/f1920/dfine_m_1920_finetune_stage3.yml: the backbone's last stage trains too (freeze_at 2), backbone
         learning rate 2e-6, encoder still frozen. Starts from step 1's last checkpoint: model and EMA weights and the EMA
         count are taken over; optimizer, scaler and warmup start new (the set of trained parameters changes)

  chunk   one chunk: --iters iterations from --resume (a checkpoint) or from the start weights, or to the end of the epoch.
          Rows in results/F1920b_chunks.jsonl, per-iteration records in results/F1920b_iters_<stage>.csv (appended)
  probe   memory probe of a stage (--iters 30), row in results/F1920b_mem.jsonl, no checkpoint
"""

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import RESULTS_DIR, ROOT, base_row, now, repo_commit
from f1920a_train import digest, load_weights

sys.path.insert(0, str(ROOT / "third_party" / "D-FINE"))

CONFIGS = {"step1": ROOT / "configs/f1920/dfine_m_1920_finetune.yml", "step2": ROOT / "configs/f1920/dfine_m_1920_finetune_stage3.yml"}
WEIGHTS = ROOT / "data/weights/dfine_m_coco.pth"
OUT = ROOT / "checkpoints" / "F1920"


class Ordered(torch.utils.data.Dataset):
    """Items are (position in epoch, dataset index). Seeds every random source for the sample before loading it."""

    def __init__(self, base, seed, epoch):
        self.base, self.seed, self.epoch = base, seed, epoch

    def __len__(self):
        return len(self.base)

    def __getitem__(self, item):
        pos, idx = item
        s = (self.seed * 1_000_003 + self.epoch * 10_007 + pos) % 2**31
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        x, t = self.base[idx]
        t["position"] = pos
        return x, t


def order(n, seed, epoch):
    g = torch.Generator().manual_seed(seed + epoch)
    return torch.randperm(n, generator=g).tolist()


def batches(perm, batch, start_iter):
    full = len(perm) // batch
    for i in range(start_iter, full):
        yield [(i * batch + j, perm[i * batch + j]) for j in range(batch)]


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all()}


def set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    torch.cuda.set_rng_state_all(s["cuda"])


def build(stage, resume, freeze_encoder=True):
    from src.core import YAMLConfig

    cfg = YAMLConfig(str(CONFIGS[stage]))
    model = cfg.model
    ckpt = torch.load(resume, map_location="cpu", weights_only=False) if resume else None
    same_stage = ckpt is not None and ckpt.get("stage") == stage
    if ckpt is None:
        load_weights(model, WEIGHTS)
    else:
        model.load_state_dict(ckpt["model"])
    if freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False
    model = model.cuda()
    criterion = cfg.criterion.cuda()
    optimizer = cfg.optimizer
    warmup = cfg.lr_warmup_scheduler
    lr_scheduler = cfg.lr_scheduler
    ema = cfg.ema
    scaler = cfg.scaler
    state = {"global_iter": 0, "epoch": 0, "epoch_iter": 0}
    if ckpt is not None:
        ema.module.load_state_dict(ckpt["ema"]["module"])
        ema.updates = ckpt["ema"]["updates"]
        if not same_stage:  # step 2 from step 1's last checkpoint: the iteration count and the epoch go on
            state = {"global_iter": ckpt["global_iter"], "epoch": ckpt["epoch"], "epoch_iter": 0}
        if same_stage:
            optimizer.load_state_dict(ckpt["optimizer"])
            scaler.load_state_dict(ckpt["scaler"])
            warmup.load_state_dict(ckpt["warmup"])
            lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
            state = {k: ckpt[k] for k in state}
            set_rng_state(ckpt["rng"])
    return cfg, model, criterion, optimizer, warmup, lr_scheduler, ema, scaler, state, same_stage


def chunk(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    cfg, model, criterion, optimizer, warmup, lr_scheduler, ema, scaler, state, resumed = build(args.stage, args.resume)
    dataset = cfg.train_dataloader.dataset
    collate = cfg.train_dataloader.collate_fn
    perm = order(len(dataset), args.seed, state["epoch"])
    per_epoch = len(perm) // args.batch
    start = state["epoch_iter"]
    stop = per_epoch if args.iters is None else min(per_epoch, start + args.iters)
    loader = torch.utils.data.DataLoader(Ordered(dataset, args.seed, state["epoch"]), batch_sampler=list(batches(perm, args.batch, start))[: stop - start],
                                         num_workers=args.workers, collate_fn=collate,
                                         generator=torch.Generator().manual_seed(args.seed))  # workers' base seed: not from the main RNG
    frozen = {"backbone_frozen_part": model.backbone if args.stage == "step1" else model.backbone.stem, "encoder": model.encoder}
    before = {k: digest(m) for k, m in frozen.items()}
    model.train()
    criterion.train()
    model.encoder.eval()
    if args.stage == "step1":
        model.backbone.eval()
    torch.cuda.reset_peak_memory_stats()
    t_start, wall0 = now(), time.perf_counter()
    rows, oom = [], None
    it = iter(loader)
    try:
        for i in range(start, stop):
            t0 = time.perf_counter()
            samples, targets = next(it)
            t_data = time.perf_counter() - t0
            ids = [int(t["image_id"]) for t in targets]
            positions = [int(t.pop("position")) for t in targets]
            if positions[0] != i * args.batch:
                raise SystemExit(f"data order broken at iteration {i}: position {positions[0]}")
            samples = samples.cuda()
            targets = [{k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]
            g = state["global_iter"]
            metas = dict(epoch=state["epoch"], step=i, global_step=g, epoch_step=per_epoch)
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
            value = float(loss.detach())
            rows.append({"stage": args.stage, "global_iter": g, "epoch": state["epoch"], "epoch_iter": i, "ms": t_iter * 1000,
                         "data_ms": t_data * 1000, "lr": optimizer.param_groups[-1]["lr"],
                         "lr_backbone": optimizer.param_groups[0]["lr"], "loss": value,
                         **{k: float(v.detach()) for k, v in loss_dict.items()}, "image_ids": " ".join(map(str, ids))})
            state["global_iter"] += 1
            state["epoch_iter"] = i + 1
            if not np.isfinite(value):
                raise SystemExit(f"loss is {value} at iteration {g}")
            if i % 500 == 0 or i == stop - 1:
                print(f"{now():%H:%M:%S} iter {g} (epoch {state['epoch']} {i}/{per_epoch}) loss {value:.3f} ms {t_iter * 1000:.0f} "
                      f"data {t_data * 1000:.0f}", flush=True)
    except torch.cuda.OutOfMemoryError as e:
        oom = str(e).splitlines()[0]
        print("out of memory:", oom, flush=True)
    wall = time.perf_counter() - wall0
    after = {k: digest(m) for k, m in frozen.items()}
    if state["epoch_iter"] >= per_epoch:  # epoch done: the next chunk starts the next epoch
        state["epoch"] += 1
        state["epoch_iter"] = 0
    path = None
    if args.save and oom is None and rows:
        d = OUT / args.name
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"iter_{state['global_iter']:06d}.pth"
        torch.save({"stage": args.stage, "model": model.state_dict(), "ema": {"module": ema.module.state_dict(), "updates": ema.updates},
                    "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "warmup": warmup.state_dict(),
                    "lr_scheduler": lr_scheduler.state_dict(), **state, "seed": args.seed, "batch": args.batch,
                    "rng": rng_state(), "config": str(CONFIGS[args.stage].relative_to(ROOT))}, path)
    timed = rows[min(20, max(len(rows) - 1, 0)):] if not resumed else rows
    row = {"run_id": f"F1920b_{args.name}_{args.stage}_{now():%Y%m%d-%H%M%S}", "date": now().isoformat(timespec="seconds"),
           "repo_commit": repo_commit(), "experiment": "F1920b", "name": args.name, "stage": args.stage, "kind": args.kind,
           "start": t_start.isoformat(timespec="seconds"), "end": now().isoformat(timespec="seconds"), "wall_s": wall,
           "resumed_from": os.path.relpath(args.resume, ROOT) if args.resume else None, "resumed_same_stage": resumed,
           "global_iter_start": rows[0]["global_iter"] if rows else None, "global_iter_end": state["global_iter"],
           "epoch": rows[0]["epoch"] if rows else None, "epoch_iter_start": start, "epoch_iter_end": start + len(rows),
           "iters_per_epoch": per_epoch, "iters_done": len(rows), "out_of_memory": oom, "batch": args.batch, "workers": args.workers,
           "seed": args.seed, "config": str(CONFIGS[args.stage].relative_to(ROOT)),
           "config_sha256": hashlib.sha256(CONFIGS[args.stage].read_bytes()).hexdigest(),
           "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
           "frozen_unchanged": before == after, "frozen_digest_after": after,
           "loss_mean": float(np.mean([r["loss"] for r in rows])) if rows else None,
           "iter_median_ms": float(np.median([r["ms"] for r in timed])) if timed else None,
           "data_wait_share": float(sum(r["data_ms"] for r in timed) / sum(r["ms"] for r in timed)) if timed else None,
           "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30, "device_total_gib": torch.cuda.mem_get_info()[1] / 2**30,
           "fits": oom is None, "lr_end": [g_["lr"] for g_ in optimizer.param_groups], "ema_updates": ema.updates,
           "checkpoint": os.path.relpath(path, ROOT) if path else None, "gpu": base_row()["gpu"], "torch": torch.__version__,
           "status": "valid", "note": args.note}
    out = RESULTS_DIR / ("F1920b_mem.jsonl" if args.kind == "probe" else "F1920b_resume_test.jsonl" if args.kind == "test" else "F1920b_chunks.jsonl")
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")
    if rows:
        csv_path = RESULTS_DIR / f"F1920b_iters_{args.name}.csv"
        new = not csv_path.exists()
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
    print(json.dumps({k: row[k] for k in ("run_id", "global_iter_start", "global_iter_end", "iters_done", "out_of_memory", "loss_mean",
                                           "iter_median_ms", "data_wait_share", "peak_reserved_gib", "frozen_unchanged", "checkpoint")}))
    if oom:
        sys.exit(3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["chunk"])
    p.add_argument("--stage", choices=list(CONFIGS), default="step1")
    p.add_argument("--name", required=True, help="run name: checkpoints/F1920/<name>/ and results/F1920b_iters_<name>.csv")
    p.add_argument("--resume")
    p.add_argument("--iters", type=int)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--kind", choices=["train", "test", "probe"], default="train")
    p.add_argument("--save", action="store_true")
    p.add_argument("--note", default="")
    args = p.parse_args()
    chunk(args)


if __name__ == "__main__":
    main()
