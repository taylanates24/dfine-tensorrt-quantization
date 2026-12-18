#!/usr/bin/env bash
# R1: build an environment from env/ in a temporary folder inside the project, compare it with its constraints and import
# the shared evaluation code without a GPU. Downloads several GB: run it under scripts/gpu_run.sh.
#   scripts/r1_env_test.sh main|trt10
# Writes results/R1_env_<name>.json. Nothing is written outside <repo>/data/r1_envtest; the folder can be deleted after.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
name=$1
case "$name" in
    main) yml=env/environment.yml; imports="common pipeline eval_coco latency build_trt layer_precision d2_quantize"; mods="torch tensorrt modelopt onnx onnxruntime cupy cv2 pycocotools polygraphy" ;;
    trt10) yml=env/environment-trt10.yml; imports="common pipeline eval_coco"; mods="torch tensorrt onnx onnxruntime pycocotools" ;;
    *) echo "main or trt10" >&2; exit 2 ;;
esac
free=$(df -BG --output=avail /mnt/c 2>/dev/null | tail -1 | tr -dc '0-9')  # WSL's virtual disk lives on C:
if [ -n "$free" ] && [ "$free" -lt 20 ]; then echo "C: has $free GB free, not started" >&2; exit 4; fi
work=$PWD/data/r1_envtest; env=$work/$name; log=$work/$name.log
mkdir -p "$work"; rm -rf "$env"
# CONDA_REGISTER_ENVS=false: conda would add the folder to ~/.conda/environments.txt
export CONDA_PKGS_DIRS=$work/pkgs CONDA_REGISTER_ENVS=false PIP_NO_CACHE_DIR=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= TMPDIR=$work/tmp
mkdir -p "$TMPDIR"
t0=$(date +%s)
conda env create -y -q -p "$env" -f "$yml" >"$log" 2>&1; conda_exit=$?
"$env/bin/python" -m pip install --progress-bar off -r "env/requirements-$name.txt" -c "env/constraints-$name.txt" >>"$log" 2>&1; pip_exit=$?
t1=$(date +%s)
"$env/bin/python" -m pip check >>"$log" 2>&1; check_exit=$?
"$env/bin/python" -m pip freeze 2>/dev/null | sed 's|^packaging @ file://.*|packaging==26.4|' | sort >"$work/$name.freeze"
(cd scripts && "$env/bin/python" - "$name" "$conda_exit" "$pip_exit" "$check_exit" "$((t1 - t0))" "$work/$name.freeze" "$imports" "$mods" "${free:-}") >>"$log" 2>&1 <<'PY'
import importlib, json, sys
from datetime import datetime
from pathlib import Path
name, conda_exit, pip_exit, check_exit, seconds, freeze, scripts, mods, free = sys.argv[1:]
norm = lambda s: s.strip().lower().replace("_", "-").split("+")[0]
have = {norm(x) for x in Path(freeze).read_text().split("\n") if x}
want = {norm(x) for x in Path(f"../env/constraints-{name}.txt").read_text().split("\n") if x}
out = {"date": datetime.now().astimezone().isoformat(timespec="seconds"), "environment": name, "python": sys.version.split()[0], "conda_exit": int(conda_exit),
       "pip_exit": int(pip_exit), "pip_check_exit": int(check_exit), "install_seconds": int(seconds), "c_free_gb_before": int(free) if free else None, "packages": len(have),
       "not_in_constraints": sorted(have - want), "in_constraints_not_needed": sorted(want - have), "imports": {}}
for kind, names in (("package", mods), ("script", scripts)):
    for m in names.split():
        try:
            out["imports"][f"{kind} {m}"] = getattr(importlib.import_module(m), "__version__", "ok")
        except Exception as e:
            out["imports"][f"{kind} {m}"] = f"FAILED {type(e).__name__}: {e}"
Path(f"../results/R1_env_{name}.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
PY
tail -45 "$log"
