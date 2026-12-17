#!/usr/bin/env bash
# Run one CPU, disk or network job that always gives way to the holder of the GPU lock:
#   scripts/d5a_yield.sh <command> [args...]
#
# The job never takes the lock, so no measurement ever waits for it. It starts only after the lock has been free for
# QUIET seconds, and its whole process group is frozen (SIGSTOP) within about a second when somebody takes the lock,
# until the lock has been free again for QUIET seconds. A network download can time out while frozen, so the caller
# must be able to run the same command again. Not for GPU work.
set -uo pipefail

LOCK="$HOME/projects/dfine-tensorrt-quantization/.gpu.lock"
QUIET="${QUIET:-20}"

# /proc/locks is only read, so this check never holds the lock itself, not even for a moment.
held() {
    local inode
    inode=$(stat -c %i "$LOCK") && grep -v -- '->' /proc/locks | grep -qE "FLOCK.*:$inode "
}

wait_quiet() {
    local free=0
    while [ "$free" -lt "$QUIET" ]; do
        if held; then free=0; else free=$((free + 1)); fi
        sleep 1
    done
}

wait_quiet
echo "yield: start $(date +%T): $*" >&2
setsid nice -n 19 "$@" &
pid=$!
trap 'kill -CONT -- -$pid 2>/dev/null; kill -- -$pid 2>/dev/null' INT TERM
while kill -0 "$pid" 2>/dev/null; do
    if held; then
        kill -STOP -- "-$pid" 2>/dev/null
        echo "yield: frozen $(date +%T)" >&2
        wait_quiet
        kill -CONT -- "-$pid" 2>/dev/null
        echo "yield: resumed $(date +%T)" >&2
    fi
    sleep 1
done
wait "$pid"
