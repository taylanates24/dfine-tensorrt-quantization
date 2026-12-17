#!/usr/bin/env bash
# A/B check of latency.py with the CUDA Graph column, in one GPU session at the locked clock:
#   scripts/gpu_run.sh scripts/graph_ab.sh <master checkout> [experiment prefix, default LGab]
#
# D1's FP16 engine is measured 3 rounds x 2 script versions: master's latency.py (experiment LGab-master, from a checkout
# of master) and this branch's (LGab-graph), which adds model-only with a CUDA Graph after the end-to-end phase of each
# repeat. The order changes every round, A B, B A, A B. Then one run of this branch's latency.py on D2's final INT8
# engine, for the byte check of graph and plain outputs on an INT8 engine. Every run checks the 2505 MHz lock itself.
# All rows go to results/latency_cuda_graph.jsonl of this branch; the old script's timing files are copied here at the end.
set -euo pipefail
cd "$(dirname "$0")/.."
OLD=$(cd "$1" && pwd)
NEW=$PWD
PY="$HOME/projects/dfine-tensorrt-quantization/.condaenv/bin/python"
FP16=engines/D1_dfine-m_fp16_tf32-on-autocast_trt-build_20261216-084515.engine
# D2's final INT8 configuration, build 1, the engine D4b measured with a graph at 640
INT8=engines/D2_kademeli_dfine-m_int8_tf32-on-encoder-decoder-noattn-nocoord-entropy-n500-b1_trt-build_20261216-223540.engine
OUT="$NEW/results/latency_cuda_graph.jsonl"
TAG="${2:-LGab}"

run() {  # $1: old or new, $2: engine, $3: precision
    local dir experiment
    if [ "$1" = old ]; then dir=$OLD; experiment=$TAG-master; else dir=$NEW; experiment=$TAG-graph; fi
    sleep 15  # latency.py stops while utilization from the previous run is still above 10%
    echo "== $(date +%T) round $round, $1 latency.py ($(git -C "$dir" rev-parse --short HEAD), $dir), $2"
    (cd "$dir" && "$PY" scripts/latency.py --backend tensorrt --engine "$2" --precision "$3" --tf32 on \
        --clock-mode locked --lock-mhz 2505 --experiment $experiment --out "$OUT" \
        --note "A/B check of feature/latency-cuda-graph, round $round, $1 latency.py.")
}

round=1; run old $FP16 fp16; run new $FP16 fp16
round=2; run new $FP16 fp16; run old $FP16 fp16
round=3; run old $FP16 fp16; run new $FP16 fp16
round=int8; run new "$INT8" int8
# the old script writes its timing files under its own checkout: copy them next to this branch's rows
for f in "$OLD"/results/timings/$TAG-master_*; do cp -n "$f" "$NEW/results/timings/"; done
echo "== $(date +%T) done"
