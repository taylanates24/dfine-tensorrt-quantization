#!/usr/bin/env bash
cd ~/projects/dfine-tq-worktrees/fp8
PY=/home/taylan/projects/dfine-tensorrt-quantization/.condaenv/bin/python
export PYTHONNOUSERSITE=1
df -BG /mnt/c | tail -1; scripts/gpu_run.sh $PY scripts/fp8_run.py eval --engine engines/FP8_dfine-m_fp8_tf32-on-fp8-full-b1_trt-build_20261219-210628.engine --note "FP8 phase, fp8-full build 1" 2>&1 | tail -3
df -BG /mnt/c | tail -1; scripts/gpu_run.sh $PY scripts/fp8_run.py eval --engine engines/FP8_dfine-m_fp8_tf32-on-fp8-full-coord-b1_trt-build_20261219-205956.engine --note "FP8 phase, fp8-full-coord build 1" 2>&1 | tail -3
df -BG /mnt/c | tail -1; scripts/gpu_run.sh $PY scripts/fp8_run.py eval --engine engines/FP8_dfine-m_fp8_tf32-on-fp8-fp16-b1_trt-build_20261219-210151.engine --note "FP8 phase, fp8-fp16 build 1" 2>&1 | tail -3
df -BG /mnt/c | tail -1; scripts/gpu_run.sh $PY scripts/fp8_run.py eval --engine engines/D1_dfine-m_fp16_tf32-on-autocast_trt-build_20261216-084515.engine --note "FP8 phase, fp16 build 1" 2>&1 | tail -3
df -BG /mnt/c | tail -1; scripts/gpu_run.sh $PY scripts/fp8_run.py eval --engine engines/D2_kademeli_dfine-m_int8_tf32-on-encoder-decoder-noattn-nocoord-entropy-n500-b1_trt-build_20261216-223540.engine --note "FP8 phase, int8 build 1" 2>&1 | tail -3
echo EVAL-DONE
