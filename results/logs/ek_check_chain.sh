#!/usr/bin/env bash
# step 2 TensorRT batch check, all four size and batch combinations
cd ~/projects/dfine-tq-worktrees/ek-olcumler
P=~/projects/dfine-tensorrt-quantization/.condaenv/bin/python
for size in 640 1920; do for b in 4 8; do
  $P scripts/ek_batch_check.py --size $size --batch $b > results/logs/ek_batch_check_${size}_b${b}.log 2>&1 || echo "CHECK FAILED $size b$b"
done; done
