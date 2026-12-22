#!/usr/bin/env bash
# step 2, 1920x1088: graph measurement only (plain and CUDA Graph model-only), every member in turn
cd ~/projects/dfine-tq-worktrees/ek-olcumler
P=~/projects/dfine-tensorrt-quantization/.condaenv/bin/python
for b in 4 8; do
  free=$(df -BG /mnt/c | awk 'NR==2{gsub("G","",$4);print $4}')
  if [ "$free" -lt 20 ]; then echo "STOP: only $free GB free on C:"; exit 3; fi
  echo "$(date +%H:%M:%S) round 1920 b$b free=${free}G"
  $P scripts/ek_batch.py round --size 1920 --batch $b --graph-only > results/logs/ek2_round_1920_b${b}_graphonly.log 2>&1 || echo "ROUND FAILED 1920 b$b"
done
