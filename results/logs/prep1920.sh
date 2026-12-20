#!/usr/bin/env bash
cd ~/projects/dfine-tq-worktrees/fp8
PY=~/projects/dfine-tensorrt-quantization/.condaenv/bin/python
export PYTHONNOUSERSITE=1
R="scripts/gpu_run.sh $PY scripts/fp8_run.py"
df -BG /mnt/c | tail -1; date
$R quantize --size 1920 2>&1 | tail -4 | cut -c1-300 || exit 1
for c in fp8-full fp8-full-coord fp8-fp16; do $R mix --size 1920 --config $c 2>&1 | tail -2 | cut -c1-200; done
for c in fp8-full fp8-full-coord fp8-fp16; do
  for i in 1 2 3; do
    df -BG /mnt/c | tail -1
    $R build --size 1920 --config $c --index $i 2>&1 | grep -v "Converting conv\|foreignNode" | tail -2 | cut -c1-300
  done
done
echo PREP-DONE; date
