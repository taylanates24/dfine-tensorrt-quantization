#!/usr/bin/env bash
cd ~/projects/dfine-tq-worktrees/fp8
PY=/home/taylan/projects/dfine-tensorrt-quantization/.condaenv/bin/python
export PYTHONNOUSERSITE=1
df -BG /mnt/c | tail -1; scripts/gpu_run.sh $PY scripts/fp8_run.py eval --engine engines/FP8_dfine-m_fp8_tf32-on-f1920-1920x1088-fp8-full-b1_trt-build_20261219-220038.engine --note "FP8 phase 1920, fp8-full build 1" 2>&1 | tail -2 | cut -c1-200
df -BG /mnt/c | tail -1; scripts/gpu_run.sh $PY scripts/fp8_run.py eval --engine engines/FP8_dfine-m_fp8_tf32-on-f1920-1920x1088-fp8-fp16-b1_trt-build_20261219-220440.engine --note "FP8 phase 1920, fp8-fp16 build 1" 2>&1 | tail -2 | cut -c1-200
df -BG /mnt/c | tail -1; scripts/gpu_run.sh $PY scripts/fp8_run.py eval --engine engines/F1920c_dfine-m_fp16_tf32-on-1920x1088-f1920-autocast-b1_trt-build_20261219-015118.engine --note "FP8 phase 1920, fp16-1920 build 1" 2>&1 | tail -2 | cut -c1-200
df -BG /mnt/c | tail -1; scripts/gpu_run.sh $PY scripts/fp8_run.py eval --engine engines/F1920c_dfine-m_int8_tf32-on-f1920-1920x1088-encoder-decoder-noattn-nocoord-entropy-n500-b1_trt-build_20261219-015757.engine --note "FP8 phase 1920, int8-d2final-1920 build 1" 2>&1 | tail -2 | cut -c1-200
df -BG /mnt/c | tail -1; date
scripts/gpu_run.sh $PY scripts/fp8_run.py round --size 1920 --configs fp8-full fp8-full-coord fp8-fp16 2>&1 | tail -5 | cut -c1-200
echo CHAIN-DONE; date
