#!/usr/bin/env bash
# step 2: 3 builds of every batch N model, 640 first. A failed build is logged and the loop goes on.
cd ~/projects/dfine-tq-worktrees/ek-olcumler
for size in 640 1920; do for b in 4 8; do for c in fp16 int8 fp8; do for i in 1 2 3; do
  free=$(df -BG /mnt/c | awk 'NR==2{gsub("G","",$4);print $4}')
  if [ "$free" -lt 20 ]; then echo "STOP: only $free GB free on C:"; exit 3; fi
  echo "$(date +%H:%M:%S) build $c $size b$b #$i free=${free}G"
  /home/taylan/projects/dfine-tensorrt-quantization/.condaenv/bin/python scripts/ek_batch.py build --config $c --size $size --batch $b --index $i > results/logs/ek2_build_${c}_${size}_b${b}_$i.log 2>&1 || echo "BUILD FAILED $c $size b$b #$i"
done; done; done; done
