#!/usr/bin/env bash
# Run one command while holding the project-wide GPU lock.
#
#   scripts/gpu_run.sh python scripts/latency.py ...
#
# Waits until the lock is free, then holds it until the command ends. The exit
# code is the command's own. The path is fixed, so that agents in other git
# worktrees use the same lock file. Do not delete the lock file: a new file
# would be a different lock. Do not nest this script: the inner call would wait
# for the outer one forever.
set -euo pipefail

LOCK="$HOME/projects/dfine-tensorrt-quantization/.gpu.lock"

if [ "$#" -eq 0 ]; then
    echo "usage: $0 <command> [args...]" >&2
    exit 2
fi

if ! flock -n "$LOCK" true; then
    echo "gpu_run: lock is held by another job, waiting" >&2
fi
exec flock "$LOCK" "$@"
