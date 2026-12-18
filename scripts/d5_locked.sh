#!/usr/bin/env bash
# Run one heavy CPU job of D5 while holding the GPU lock, so no measurement runs beside it, but start it only when the
# lock is free: it never queues in front of a waiting GPU job. Checks every 30 s with flock -n.
#   scripts/d5_locked.sh <command> [args...]
set -uo pipefail
LOCK="$HOME/projects/dfine-tensorrt-quantization/.gpu.lock"
while true; do
    flock -n -E 200 "$LOCK" "$@"
    code=$?
    [ "$code" -ne 200 ] && exit "$code"
    sleep 30
done
