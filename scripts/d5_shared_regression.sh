#!/usr/bin/env bash
# Regression check of the shared scripts after the YOLO26 changes, in one GPU session:
#   scripts/gpu_run.sh scripts/d5_shared_regression.sh
#
# 1. D1's FP16 engine and its FP32 engine with TF32 off, through eval_coco.py. mAP and detections must be identical to
#    D1's rows (0.5223 and 0.5228) and their files in data/detections.
# 2. latency.py once on the FP16 engine, default clock: a short check that the changed end-to-end code runs. It is not a
#    reported measurement.
# 3. YOLO26m in .condaenv-yolo: eval_coco.py with the PyTorch backend at eval batch 16, as Ultralytics' val, then
#    latency.py with the PyTorch backend, also a short check only.
# Rows go to results/D5_shared.jsonl. Run from the worktree root.
set -euo pipefail
cd "$(dirname "$0")/.."
FP16=engines/D1_dfine-m_fp16_tf32-on-autocast_trt-build_20261216-084515.engine
FP32=engines/D1_dfine-m_fp32_tf32-off_trt-build_20261216-084215.engine
PY_MAIN="$HOME/projects/dfine-tensorrt-quantization/.condaenv/bin/python"
PY_YOLO="$HOME/projects/dfine-tensorrt-quantization/.condaenv-yolo/bin/python"
OUT=(--experiment D5_shared --note "regression check of feature/d5-shared-eval.")

echo "== $(date +%T) D-FINE FP16 eval"
"$PY_MAIN" scripts/eval_coco.py --backend tensorrt --engine $FP16 --precision fp16 --tf32 on "${OUT[@]}"
echo "== $(date +%T) D-FINE FP32 TF32 off eval"
"$PY_MAIN" scripts/eval_coco.py --backend tensorrt --engine $FP32 --precision fp32 --tf32 off "${OUT[@]}"
sleep 20  # latency.py stops while utilization from the eval is still above 10%
echo "== $(date +%T) D-FINE FP16 latency, short check"
"$PY_MAIN" scripts/latency.py --backend tensorrt --engine $FP16 --precision fp16 --tf32 on --clock-mode default "${OUT[@]}"

source "$HOME/projects/dfine-tensorrt-quantization/scripts/d5a_env.sh"
echo "== $(date +%T) YOLO26m PyTorch eval, batch 16"
"$PY_YOLO" scripts/eval_coco.py --model yolo26m --backend torch --eval-batch 16 "${OUT[@]}"
sleep 20
echo "== $(date +%T) YOLO26m PyTorch latency, short check"
"$PY_YOLO" scripts/latency.py --model yolo26m --backend torch --clock-mode default "${OUT[@]}"
echo "== $(date +%T) done"
