"""F1920b driver: the long fine-tune in chunks, each chunk and each evaluation taking the GPU lock on its own.

Step 1 (variant A, from data/weights/dfine_m_coco.pth): chunks of 5000 iterations to the end of one epoch. After each
chunk: the 500-image subset mAP of its EMA weights. After the epoch: full val2017 mAP. If it is at least THRESHOLD (0.5123,
Taylan's decision) the driver stops. Otherwise step 2: a 30-iteration memory probe of the step 2 configuration from
step 1's last checkpoint (stop if batch 4 does not fit), then one more epoch in the same chunks, subset mAP after each
and full val2017 mAP at the end. A chunk that fails is retried once from the last checkpoint; a second failure stops the
driver. At the end checkpoints/F1920/best.pth is a symbolic link to the checkpoint with the highest full val2017 mAP,
recorded in results/F1920b_best.json. Log of the driver's decisions: results/F1920b_driver.jsonl.

--continue-step2 goes on with step 2 from its last checkpoint (the first run stopped there after two out-of-memory
errors): the rest of the epoch in the same chunks, full val2017 mAP of the end, and best.pth chosen among every full
val2017 result of F1920b.

Disk rule (2026-12-18): Windows ran out of space on C:, where WSL's virtual disk and swap live; `df` inside Linux does not show
that limit. The free space of C: is read before every chunk and evaluation and written to the log and to the chunk's
note. A chunk is not started below MIN_FREE_GB. After a failed chunk the free space and `free -g` are logged.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from common import RESULTS_DIR, ROOT, now

PY = sys.executable
RUN = str(Path.home() / "projects/dfine-tensorrt-quantization/scripts/gpu_run.sh")
THRESHOLD = 0.5123
CHUNK = 5000
MIN_FREE_GB = 50  # for this training; the project's general limit is 20
OUT = ROOT / "checkpoints" / "F1920"


def log(**kw):
    row = {"date": now().isoformat(timespec="seconds"), **kw}
    with open(RESULTS_DIR / "F1920b_driver.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(row, flush=True)


def c_free_gb():
    """Free space of the Windows drive C: in GB. Stops if it cannot be read."""
    out = subprocess.run(["df", "-BG", "--output=avail", "/mnt/c"], capture_output=True, text=True, check=True).stdout
    return int(out.split()[-1].rstrip("G"))


def check_disk(step):
    free = c_free_gb()
    log(event="disk check", step=step, c_free_gb=free, limit_gb=MIN_FREE_GB)
    if free < MIN_FREE_GB:
        log(event="stop: C: is below the limit", step=step, c_free_gb=free)
        raise SystemExit(4)
    return free


def locked(*cmd):
    print(now().strftime("%H:%M:%S"), " ".join(cmd), flush=True)
    return subprocess.run([RUN, PY, *cmd], cwd=ROOT, env=os.environ | {"PYTHONNOUSERSITE": "1"}).returncode


def last_checkpoint(name):
    files = sorted((OUT / name).glob("iter_*.pth"))
    return files[-1] if files else None


def chunk_rows(name):
    path = RESULTS_DIR / "F1920b_chunks.jsonl"
    return [json.loads(x) for x in open(path)] if path.exists() else []


def epoch_of(ckpt):
    import torch

    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    return c["epoch"], c["epoch_iter"], c["stage"]


def run_epoch(stage, name, start_ckpt):
    """Chunks until one epoch of this stage is complete. The epoch is the one start_ckpt is in (0 without a checkpoint);
    a checkpoint of this stage whose epoch is past it marks the end (f1920_train.py moves to the next epoch at its end)."""
    ckpt = start_ckpt
    target = epoch_of(ckpt)[0] if ckpt is not None else 0
    while True:
        if ckpt is not None:
            epoch, _, ck_stage = epoch_of(ckpt)
            if ck_stage == stage and epoch > target:
                return ckpt
        for attempt in (1, 2):
            free = check_disk(f"{stage} chunk from {ckpt.stem if ckpt else 'the start weights'}, attempt {attempt}")
            args = ["scripts/f1920_train.py", "chunk", "--stage", stage, "--name", name, "--iters", str(CHUNK), "--save", "--seed", "0",
                    "--note", f"F1920b {stage}, chunk of {CHUNK}. C: {free} GB free before the chunk."]
            if ckpt is not None:
                args += ["--resume", str(ckpt)]
            code = locked(*args)
            new = last_checkpoint(name)
            if code == 0 and new is not None and new != ckpt:
                break
            log(event="chunk failed", stage=stage, attempt=attempt, code=code, resume=str(ckpt), c_free_gb=c_free_gb(),
                free_g=subprocess.run(["free", "-g"], capture_output=True, text=True).stdout)
            if attempt == 2:
                log(event="stop: second failure", stage=stage)
                raise SystemExit(1)
        ckpt = new
        gi = int(ckpt.stem.split("_")[1])
        locked("scripts/f1920b_eval.py", "subset", "--weights", str(ckpt), "--label", f"{stage}-{gi}",
               "--note", f"F1920b {stage}, after global iteration {gi}")
        log(event="chunk done", stage=stage, checkpoint=os.path.relpath(ckpt, ROOT))


def full_map(ckpt, note):
    check_disk(f"full val2017 of {ckpt.stem}")
    locked("scripts/f1920b_eval.py", "full", "--weights", str(ckpt), "--note", note)
    rows = [json.loads(x) for x in open(RESULTS_DIR / "F1920b.jsonl")]
    row = rows[-1]
    if os.path.relpath(ckpt, ROOT) not in row["note"]:
        raise SystemExit(f"last full evaluation is not of {ckpt}")
    return row["map50_95"], row["run_id"]


def mark_best(results):
    best = max(results, key=lambda r: r[1])
    link = OUT / "best.pth"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(os.path.relpath(best[0], OUT))
    (RESULTS_DIR / "F1920b_best.json").write_text(json.dumps(
        {"date": now().isoformat(timespec="seconds"), "best": os.path.relpath(best[0], ROOT), "map50_95": best[1], "eval_run_id": best[2],
         "link": os.path.relpath(link, ROOT), "candidates": [{"checkpoint": os.path.relpath(c, ROOT), "map50_95": m, "eval_run_id": i}
                                                             for c, m, i in results]}, indent=1) + "\n")
    log(event="best marked", best=os.path.relpath(best[0], ROOT), map50_95=best[1])


def continue_step2():
    start = last_checkpoint("step2")
    log(event="start: step 2 goes on", checkpoint=os.path.relpath(start, ROOT), chunk=CHUNK)
    end = run_epoch("step2", "step2", start)
    m, _ = full_map(end, "F1920b step 2 end (one more epoch, backbone stage 3 open)")
    log(event="step 2 done", checkpoint=os.path.relpath(end, ROOT), map50_95=m)
    results = []
    for r in map(json.loads, open(RESULTS_DIR / "F1920b.jsonl")):  # every full val2017 result of this phase
        ckpt = re.search(r"EMA weights of (checkpoints/F1920/\S+?\.pth)", r["note"])
        if ckpt and r["status"] == "valid":
            results.append((ROOT / ckpt.group(1), r["map50_95"], r["run_id"]))
    mark_best(results)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--resume-step1", help="go on with step 1 from this checkpoint (after a stop)")
    p.add_argument("--continue-step2", action="store_true", help="finish step 2 from its last checkpoint")
    args = p.parse_args()
    if args.continue_step2:
        return continue_step2()
    log(event="start", threshold=THRESHOLD, chunk=CHUNK)
    end1 = run_epoch("step1", "step1", Path(args.resume_step1) if args.resume_step1 else last_checkpoint("step1"))
    m1, id1 = full_map(end1, "F1920b step 1 end (one epoch, variant A)")
    results = [(end1, m1, id1)]
    log(event="step 1 done", checkpoint=os.path.relpath(end1, ROOT), map50_95=m1, threshold=THRESHOLD)
    if m1 >= THRESHOLD:
        log(event="decision: no step 2", reason=f"{m1:.4f} >= {THRESHOLD}")
        mark_best(results)
        return
    log(event="decision: step 2", reason=f"{m1:.4f} < {THRESHOLD}")
    code = locked("scripts/f1920_train.py", "chunk", "--stage", "step2", "--name", "step2_probe", "--iters", "30", "--kind", "probe",
                  "--resume", str(end1), "--note", "F1920b step 2 memory probe, batch 4")
    probe = [json.loads(x) for x in open(RESULTS_DIR / "F1920b_mem.jsonl")][-1]
    if code != 0 or not probe["fits"]:
        log(event="stop: step 2 does not fit at batch 4", code=code, out_of_memory=probe.get("out_of_memory"))
        mark_best(results)
        return
    end2 = run_epoch("step2", "step2", end1)
    m2, id2 = full_map(end2, "F1920b step 2 end (one more epoch, backbone stage 3 open)")
    results.append((end2, m2, id2))
    log(event="step 2 done", checkpoint=os.path.relpath(end2, ROOT), map50_95=m2)
    mark_best(results)


if __name__ == "__main__":
    main()
