#!/usr/bin/env bash
# 2026-12-22: priority 1 step 2 1920 rounds, 2 step 3b "typical", 3 TensorRT batch check. Run under scripts/gpu_run.sh.
cd ~/projects/dfine-tq-worktrees/ek-olcumler
P=~/projects/dfine-tensorrt-quantization/.condaenv/bin/python
chk() { free=$(df -BG /mnt/c | awk 'NR==2{gsub("G","",$4);print $4}'); if [ "$free" -lt 20 ]; then echo "STOP: only $free GB free"; exit 3; fi; echo "$(date +%H:%M:%S) $* free=${free}G"; }
chk step2-1920
bash results/logs/ek2_rounds1920.sh
step() { chk "$*"; $P scripts/ek_d2c.py "$@" > results/logs/ek3b_$(echo "$*" | tr ' -' '__').log 2>&1 || echo "FAILED $*"; }
step quantize1920 --first typical; step derive1920 --first typical; step trt1920 --first typical
chk batchcheck
bash results/logs/ek_check_chain.sh
echo "$(date +%H:%M:%S) chain done"
