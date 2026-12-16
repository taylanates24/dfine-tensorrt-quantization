#!/usr/bin/env bash
# Create the Windows environment of D1b in C:\dfine-trt-win. Run it under the GPU lock, because it is heavy disk work:
#   scripts/gpu_run.sh scripts/d1b_win_setup.sh
# The installer runs for the current user only, with no PATH entry, registry key, shortcut or Python registration.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
WIN=/mnt/c/dfine-trt-win
TAG=26.9.4-2
EXE=Miniforge3-$TAG-Windows-x86_64.exe
URL=https://github.com/conda-forge/miniforge/releases/download/$TAG

mkdir -p "$WIN"/{downloads,tmp,cache,logs,repo/scripts}
cp "$REPO"/scripts/d1b_win.cmd "$REPO"/scripts/d1b_requirements_win.in "$WIN/repo/scripts/"
grep -v '^packaging @' "$REPO/requirements.lock" | grep -vE '^(torch|torchvision)==' > "$WIN/repo/scripts/constraints.txt"
echo 'packaging==26.4' >> "$WIN/repo/scripts/constraints.txt"
cd "$WIN"
win() { cmd.exe /c 'C:\dfine-trt-win\repo\scripts\d1b_win.cmd' "$@" < /dev/null; }

# Read-only snapshot of the places outside the folder that an installer could change.
footprint() {
    powershell.exe -NoProfile -Command '
        "user PATH: "    + [Environment]::GetEnvironmentVariable("Path", "User")
        "machine PATH: " + [Environment]::GetEnvironmentVariable("Path", "Machine")
        "HKCU Python: "  + ((Get-ChildItem HKCU:\Software\Python -Recurse -EA 0 | % Name) -join "; ")
        "HKCU Uninstall: " + ((Get-ChildItem HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall -EA 0 | % PSChildName) -join "; ")
        "conda environments.txt: " + ((Get-Content $HOME\.conda\environments.txt -EA 0) -join "; ")
        "Start Menu: " + ((Get-ChildItem "$env:APPDATA\Microsoft\Windows\Start Menu\Programs" -EA 0 | % Name) -join "; ")
    ' < /dev/null | tr -d '\r'
}

[ -f logs/footprint_before.txt ] || footprint > logs/footprint_before.txt

if [ ! -x miniforge/python.exe ]; then
    curl -sSLf -o "downloads/$EXE" "$URL/$EXE"
    curl -sSLf -o "downloads/$EXE.sha256" "$URL/$EXE.sha256"
    (cd downloads && sha256sum -c <(tr -d '\r' < "$EXE.sha256"))
    powershell.exe -NoProfile -Command "
        \$env:TEMP = 'C:\dfine-trt-win\tmp'; \$env:TMP = \$env:TEMP; \$env:CONDA_REGISTER_ENVS = 'false'
        \$p = Start-Process -Wait -PassThru 'C:\dfine-trt-win\downloads\\$EXE' -ArgumentList '/InstallationType=JustMe /AddToPath=0 /RegisterPython=0 /NoRegistry=1 /NoShortcuts=1 /S /D=C:\dfine-trt-win\miniforge'
        exit \$p.ExitCode" < /dev/null
fi
win 'C:\dfine-trt-win\miniforge\Scripts\conda.exe' create -y -q -p 'C:\dfine-trt-win\env' --override-channels -c conda-forge \
    python=3.11.9 pip setuptools=84.2.1 packaging=26.4
win python -m pip install --no-cache-dir --progress-bar off -r scripts/d1b_requirements_win.in -c scripts/constraints.txt
footprint > logs/footprint_after.txt
diff logs/footprint_before.txt logs/footprint_after.txt && echo "footprint outside the folder: unchanged"
win python -c "import sys, torch, tensorrt; print(sys.version); print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), tensorrt.__version__)"
echo SETUP_DONE
