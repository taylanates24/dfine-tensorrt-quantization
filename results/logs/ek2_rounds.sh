#!/usr/bin/env bash
# step 2: one round per size and batch, every member in turn (3 builds each), latency.py --batch N --images 8 then the graph measurement
cd ~/projects/dfine-tq-worktrees/ek-olcumler
P=~/projects/dfine-tensorrt-quantization/.condaenv/bin/python
for size in 640 1920; do for b in 4 8; do
  free=$(df -BG /mnt/c | awk 'NR==2{gsub("G","",$4);print $4}')
  if [ "$free" -lt 20 ]; then echo "STOP: only $free GB free on C:"; exit 3; fi
  echo "$(date +%H:%M:%S) round $size b$b free=${free}G"
  $P scripts/ek_batch.py round --size $size --batch $b > results/logs/ek2_round_${size}_b${b}.log 2>&1 || echo "ROUND FAILED $size b$b"
done; done
