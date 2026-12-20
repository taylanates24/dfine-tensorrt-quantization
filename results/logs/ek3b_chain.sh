#!/usr/bin/env bash
# step 3b: 1920 first-image trial. Waits for the GPU lock in the caller (scripts/gpu_run.sh).
cd ~/projects/dfine-tq-worktrees/ek-olcumler
P=~/projects/dfine-tensorrt-quantization/.condaenv/bin/python
step() {
  free=$(df -BG /mnt/c | awk 'NR==2{gsub("G","",$4);print $4}')
  if [ "$free" -lt 20 ]; then echo "STOP: only $free GB free on C:"; exit 3; fi
  echo "$(date +%H:%M:%S) $* free=${free}G"
  $P scripts/ek_d2c.py "$@" > results/logs/ek3b_$(echo "$*" | tr ' -' '__').log 2>&1 || echo "FAILED $*"
}
step choose1920
for f in high typical; do step quantize1920 --first $f; step derive1920 --first $f; step trt1920 --first $f; done
