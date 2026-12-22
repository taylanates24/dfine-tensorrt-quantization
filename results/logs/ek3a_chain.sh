#!/usr/bin/env bash
# step 3a: scale swaps first-high <- first-typical at 640, ORT mAP each
cd ~/projects/dfine-tq-worktrees/ek-olcumler
P=~/projects/dfine-tensorrt-quantization/.condaenv/bin/python
swap() { n=$1; shift; free=$(df -BG /mnt/c | awk 'NR==2{gsub("G","",$4);print $4}'); if [ "$free" -lt 20 ]; then echo STOP; exit 3; fi
  echo "$(date +%H:%M:%S) swap $n"; $P scripts/ek_d2c.py swap --name $n "$@" > results/logs/ek3a_swap_$n.log 2>&1 || { echo "FAILED swap $n"; return; }
  $P scripts/ek_d2c.py ort --name $n > results/logs/ek3a_ort_$n.log 2>&1 || echo "FAILED ort $n"; }
swap all --match .
swap top10 --top 10
swap top30 --top 30
swap dec --match '/model/decoder'
swap enc --match '/model/encoder'
swap bb --match '/model/backbone'
echo "$(date +%H:%M:%S) done"
