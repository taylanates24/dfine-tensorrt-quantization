#!/usr/bin/env bash
# Environment, weights and dataset layout for YOLO26m. Heavy disk and network work that must not delay or disturb a
# GPU job, so it runs only while the GPU lock is free:
#   scripts/d5a_yield.sh scripts/d5a_setup.sh
# It can be frozen at any moment, so every step can be repeated and downloads are retried.
# Nothing here imports torch or ultralytics, so CUDA is never opened.
# Images and annotations are links to data/coco, which is only read.
set -euo pipefail
cd "$(dirname "$0")/.."

retry() {
    local i
    for i in 1 2 3 4 5; do
        "$@" && return 0
        echo "attempt $i failed: $1 $2" >&2
        sleep 5
    done
    return 1
}
fetch() { [ -f "$2" ] || { retry curl -sSLf -C - -o "$2.part" "$1" && mv "$2.part" "$2"; }; }

ULTRALYTICS=8.4.242
WEIGHTS_URL=https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt
WEIGHTS_SHA=401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7  # digest shown by the GitHub release
LABELS_URL=https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels-segments.zip

if [ ! -x .condaenv-yolo/bin/python ]; then
    CONDA_REGISTER_ENVS=false retry "$HOME/miniforge3/bin/conda" create -y -q -p ./.condaenv-yolo --override-channels -c conda-forge \
        python=3.11.9 pip
fi
source scripts/d5a_env.sh
export PIP_CACHE_DIR="$PWD/data/d5a_yolo/pip-cache"
retry python -m pip install -q --progress-bar off --resume-retries 20 --timeout 60 "ultralytics==$ULTRALYTICS" torch==2.15.0 torchvision==0.29.2 \
    tensorrt==11.5.0.63 pycocotools==2.0.11 faster-coco-eval==1.8.1 nvidia-ml-py==13.620.70 tzdata
python -m pip check
python -m pip freeze --exclude-editable > requirements-yolo.lock

W=data/weights/yolo26m.pt
fetch "$WEIGHTS_URL" $W
echo "$WEIGHTS_SHA  $W" | sha256sum -c

D=data/d5a_yolo
mkdir -p $D/coco/images $D/zips
fetch "$LABELS_URL" $D/zips/labels.zip
sha256sum $D/zips/labels.zip
# The archive holds coco/labels/{train2017,val2017}, the image lists and its own copy of the annotations. Only the
# val2017 labels and list are used, the annotations come from data/coco.
unzip -qo $D/zips/labels.zip 'coco/labels/val2017/*' coco/val2017.txt -d $D
ln -sfn ../../../coco/val2017 $D/coco/images/val2017
ln -sfn ../../coco/annotations $D/coco/annotations
python - <<'P'
import json
import re
import sys
from importlib.metadata import distribution
from pathlib import Path
root = Path("data/d5a_yolo/coco").resolve()
# Ultralytics has its own YAML reader and does not install PyYAML, so the class names are copied as text.
src = Path(distribution("ultralytics").locate_file("ultralytics/cfg/datasets/coco.yaml")).read_text()
names = re.search(r"^names:\n((?:  \d+: .+\n)+)", src, re.M).group(0)
assert names.count("\n") == 81, "expected 80 classes"
Path("data/d5a_yolo/coco-val.yaml").write_text(f"path: {json.dumps(str(root))}\ntrain: val2017.txt\nval: val2017.txt\n{names}")
names = [x for x in (root / "val2017.txt").read_text().split()]
ok = len(names) == 5000 and all((root / n).is_file() for n in names)
print(len(names), "images listed, all present:", ok, "| label files:", len(list((root / "labels/val2017").glob("*.txt"))))
sys.exit(0 if ok else 1)
P
echo SETUP_DONE
