#!/usr/bin/env bash
# D5 additions to .condaenv-yolo: the ONNX tools for the YOLO26m export and the ONNX Runtime check, at the versions of
# the main environment (requirements.lock). onnxruntime is the CPU build, the checks never use the GPU.
# Network and disk work, so it runs only while the GPU lock is free:
#   scripts/d5a_yield.sh scripts/d5_setup.sh
# Writes requirements-yolo-d5.lock, the full freeze of .condaenv-yolo after the additions.
set -euo pipefail
cd "$(dirname "$0")/.."
MAIN="$HOME/projects/dfine-tensorrt-quantization"
source "$MAIN/scripts/d5a_env.sh"
export PIP_CACHE_DIR="$MAIN/data/d5a_yolo/pip-cache"
python -m pip install -q --progress-bar off --timeout 60 onnx==1.21.0 onnxslim==0.1.100 onnxruntime==1.30.0
python -m pip check
python -m pip freeze --exclude-editable > requirements-yolo-d5.lock
echo D5_SETUP_DONE
