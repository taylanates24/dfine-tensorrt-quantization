#!/usr/bin/env bash
cd ~/projects/dfine-tq-worktrees/fp8
PY=~/projects/dfine-tensorrt-quantization/.condaenv/bin/python
export PYTHONNOUSERSITE=1
for c in fp8-full fp8-full-coord fp8-int8 fp8-int8-fp16; do
  df -BG /mnt/c | tail -1; date
  scripts/gpu_run.sh $PY scripts/fp8_run.py ort --config $c 2>&1 | grep -E "map50_95|label|Error|error" | head -5
done
echo ORT-DONE; date
