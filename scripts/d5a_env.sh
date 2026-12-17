# Source this before running YOLO26 scripts: `source scripts/d5a_env.sh`
#
# Ultralytics sends anonymous usage events, installs missing packages by itself and writes settings to the home folder
# by default. All three are turned off or moved into data/d5a_yolo here.
_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$_root/.condaenv-yolo/bin:$PATH"
export PYTHONNOUSERSITE=1
export YOLO_OFFLINE=true
export YOLO_AUTOINSTALL=false
export YOLO_CONFIG_DIR="$_root/data/d5a_yolo/config"
export MPLCONFIGDIR="$_root/data/d5a_yolo/config"
mkdir -p "$YOLO_CONFIG_DIR"
unset _root
