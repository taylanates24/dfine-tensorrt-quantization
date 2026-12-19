#!/usr/bin/env bash
cd ~/projects/dfine-tq-worktrees/fp8
PY=~/projects/dfine-tensorrt-quantization/.condaenv/bin/python
export PYTHONNOUSERSITE=1
R="scripts/gpu_run.sh $PY scripts/fp8_run.py"
for c in fp8-bb fp8-attn; do
  df -BG /mnt/c | tail -1
  $R mix --size 640 --config $c 2>&1 | tail -1
  $R build --config $c --index 1 2>&1 | grep -v "Converting conv\|foreignNode" | tail -1 | cut -c1-250
  E=$($PY - <<PYEOF
import sys; sys.path.insert(0,'scripts')
import fp8_run
print(fp8_run.builds("$c",640)[0])
PYEOF
)
  $R eval --engine $E --note "FP8 phase diagnosis, $c build 1" 2>&1 | tail -1
done
$PY - > results/logs/profile_engines.txt <<'PYEOF'
import sys; sys.path.insert(0,'scripts')
import fp8_run
e=[fp8_run.reference_builds("fp16",640)[0], fp8_run.reference_builds("int8",640)[0]]+[fp8_run.builds(c,640)[0] for c in ("fp8-full","fp8-fp16")]
e+=[fp8_run.reference_builds("fp16",1920)[0], fp8_run.reference_builds("int8",1920)[0]]+[fp8_run.builds(c,1920)[0] for c in ("fp8-full","fp8-fp16")]
print(" ".join(e))
PYEOF
df -BG /mnt/c | tail -1
$R profile --engines $(cat results/logs/profile_engines.txt) 2>&1 | tail -10 | cut -c1-250
echo EXTRAS-DONE; date
