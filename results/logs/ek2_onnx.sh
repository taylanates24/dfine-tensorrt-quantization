#!/usr/bin/env bash
cd ~/projects/dfine-tq-worktrees/ek-olcumler
for size in 640 1920; do for b in 4 8; do for c in fp16 int8 fp8; do
  /home/taylan/projects/dfine-tensorrt-quantization/.condaenv/bin/python scripts/ek_batch.py onnx --config $c --size $size --batch $b > results/logs/ek2_onnx_${c}_${size}_b${b}.log 2>&1 || echo FAILED $c $size $b
  /home/taylan/projects/dfine-tensorrt-quantization/.condaenv/bin/python scripts/ek_batch.py verify --config $c --size $size --batch $b >> results/logs/ek2_onnx_${c}_${size}_b${b}.log 2>&1 || echo VERIFYFAILED $c $size $b
done; done; done
