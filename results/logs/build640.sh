#!/usr/bin/env bash
cd ~/projects/dfine-tq-worktrees/fp8
PY=~/projects/dfine-tensorrt-quantization/.condaenv/bin/python
for c in fp8-full fp8-full-coord fp8-fp16 fp8-int8 fp8-int8-fp16; do
  for i in 1 2 3; do
    df -BG /mnt/c | tail -1
    PYTHONNOUSERSITE=1 scripts/gpu_run.sh $PY scripts/fp8_run.py build --config $c --index $i 2>&1 | grep -v "Converting conv\|foreignNode" | tail -3
  done
done
echo ALL-DONE
