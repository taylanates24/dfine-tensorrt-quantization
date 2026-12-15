# Source this before running any script: `source scripts/env.sh`
#
# If CUDA crashes at startup with "free(): invalid pointer", check that no Linux NVIDIA driver package
# (libnvidia-compute-*) is installed inside WSL. The Windows driver supplies these libraries.
export PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.condaenv/bin:$PATH"
export PYTHONNOUSERSITE=1
