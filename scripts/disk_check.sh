#!/usr/bin/env bash
# Free space on Windows' C: before a long step. WSL's virtual disk and swap file live there: on 2026-12-18 a full C: crashed
# WSL while `df` inside Linux still showed hundreds of GB free.
#   scripts/disk_check.sh <step name> <record.jsonl>
# Appends date, step and free GB to the record. Exit 4, so that the step does not start, below 20 GB or if C: cannot be
# read; a warning below 50 GB.
set -uo pipefail
step=$1; out=$2
free=$(df -BG --output=avail /mnt/c 2>/dev/null | tail -1 | tr -dc '0-9')
printf '{"date": "%s", "step": "%s", "c_free_gb": %s}\n' "$(TZ=Europe/Istanbul date +%Y-%m-%dT%H:%M:%S%:z)" "$step" "${free:-null}" >> "$out"
if [ -z "$free" ] || [ "$free" -lt 20 ]; then
    echo "disk_check: C: has ${free:-unknown} GB free, $step not started" >&2; exit 4
fi
[ "$free" -lt 50 ] && echo "disk_check: WARNING: only ${free} GB free on C:" >&2
echo "disk_check: ${free} GB free on C:, $step"
