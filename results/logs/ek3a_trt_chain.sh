#!/usr/bin/env bash
cd ~/projects/dfine-tq-worktrees/ek-olcumler
P=~/projects/dfine-tensorrt-quantization/.condaenv/bin/python
for n in bb top30; do echo "$(date +%H:%M:%S) trt $n"; $P scripts/ek_d2c.py trt --name $n > results/logs/ek3a_trt_$n.log 2>&1 || echo "FAILED trt $n"; done
echo "$(date +%H:%M:%S) done"
