#!/usr/bin/env bash
cd ~/projects/dfine-tq-worktrees/ek-olcumler
/home/taylan/projects/dfine-tensorrt-quantization/.condaenv/bin/python scripts/ek_run.py round --set diag1920 || exit 1
/home/taylan/projects/dfine-tensorrt-quantization/.condaenv/bin/python scripts/ek_run.py check --engine $(ls engines/EK_dfine-m_int8_tf32-on-f1920-1920x1088-diag-pan-decoder-b1_trt-build_*.engine | head -1)
