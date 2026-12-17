#!/usr/bin/env bash
# A/B latency check of the shared scripts, in one GPU session at the locked clock:
#   scripts/gpu_run.sh scripts/d5_shared_ab.sh <master checkout> [experiment prefix, default D5ab]
#
# D1's FP16 engine is measured 3 rounds x 2 script versions with latency.py: master's scripts (experiment D5ab-master,
# from a detached checkout of master) and this branch's (D5ab-shared). The order changes every round, A B, B A, A B, so
# a slow drift of the GPU state affects both sides alike. Every run checks the 2505 MHz lock itself and stops if it is
# not held. All rows go to results/D5_shared_ab.jsonl of this branch.
set -euo pipefail
cd "$(dirname "$0")/.."
OLD=$(cd "$1" && pwd)
NEW=$PWD
PY="$HOME/projects/dfine-tensorrt-quantization/.condaenv/bin/python"
ENGINE=engines/D1_dfine-m_fp16_tf32-on-autocast_trt-build_20261216-084515.engine
OUT="$NEW/results/D5_shared_ab.jsonl"
TAG="${2:-D5ab}"  # experiment prefix, a new one for every session

run() {  # $1: old or new
    local dir experiment
    if [ "$1" = old ]; then dir=$OLD; experiment=$TAG-master; else dir=$NEW; experiment=$TAG-shared; fi
    sleep 15  # latency.py stops while utilization from the previous run is still above 10%
    echo "== $(date +%T) round $round, $1 scripts ($(git -C "$dir" rev-parse --short HEAD), $dir)"
    (cd "$dir" && "$PY" scripts/latency.py --backend tensorrt --engine $ENGINE --precision fp16 --tf32 on \
        --clock-mode locked --lock-mhz 2505 --experiment $experiment --out "$OUT" \
        --note "A/B check of feature/d5-shared-eval, round $round, $1 scripts.")
}

round=1; run old; run new
round=2; run new; run old
round=3; run old; run new
echo "== $(date +%T) done"
