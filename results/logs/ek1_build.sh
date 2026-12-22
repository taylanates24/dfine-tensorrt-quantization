#!/usr/bin/env bash
cd ~/projects/dfine-tq-worktrees/ek-olcumler
for i in 1 2 3; do /home/taylan/projects/dfine-tensorrt-quantization/.condaenv/bin/python scripts/ek_run.py build-diag --index $i || exit 1; done
