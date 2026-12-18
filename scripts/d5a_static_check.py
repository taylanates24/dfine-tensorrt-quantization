# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""Facts for the D5a documents that need no GPU. Reads files only, imports neither torch nor ultralytics.

  .condaenv-yolo/bin/python scripts/d5a_static_check.py

Output: results/D5a_prep.json
"""

import ast
import hashlib
import json
import platform
import re
from importlib.metadata import distribution, distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "data/weights/yolo26m.pt"
RELEASE_SHA = "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7"  # GitHub release ultralytics/assets v8.4.0
MINIMUM = (8, 4, 217)  # first version whose TensorRT 11 INT8 export calibrates with entropy


def literal(path, name):
    """Value of a module-level assignment or of a function's returned literal."""
    for node in ast.walk(ast.parse(Path(path).read_text())):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return ast.literal_eval(node.value)
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.literal_eval(next(n for n in ast.walk(node) if isinstance(n, ast.Return)).value)
    raise KeyError(name)


def main():
    ultra = distribution("ultralytics")
    base = Path(ultra.locate_file("ultralytics"))
    engine = (base / "utils/export/engine.py").read_text()
    call = next(n for n in ast.walk(ast.parse(engine)) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "modelopt_quantize")
    # Ultralytics has its own YAML reader and does not install PyYAML. These are the names the evaluation will use.
    names = {int(i): n for i, n in re.findall(r"^  (\d+): (.+)$", (ROOT / "data/d5a_yolo/coco-val.yaml").read_text(), re.M)}
    ann = json.loads((ROOT / "data/coco/annotations/instances_val2017.json").read_text())
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    ids = literal(base / "data/converter.py", "coco80_to_coco91_class")
    ours = literal(ROOT / "scripts/pipeline.py", "COCO_IDS")
    labels = ROOT / "data/d5a_yolo/coco/labels/val2017"
    listed = (ROOT / "data/d5a_yolo/coco/val2017.txt").read_text().split()
    sha = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    lock = {p.split("==")[0].lower(): p.split("==")[1] for p in (ROOT / "requirements.lock").read_text().split() if "==" in p}
    packages = {d.metadata["Name"].lower(): d.version for d in distributions()}
    out = {
        "python": platform.python_version(),
        "ultralytics": ultra.version, "ultralytics_license": ultra.metadata["License-Expression"] or ultra.metadata["License"],
        "ultralytics_at_least_8.4.217": tuple(map(int, ultra.version.split("."))) >= MINIMUM,
        "modelopt_quantize_arguments": [k.arg for k in call.keywords],  # no calibration_method: ModelOpt's default, entropy
        "weights": {"file": str(WEIGHTS.relative_to(ROOT)), "bytes": WEIGHTS.stat().st_size, "sha256": sha, "matches_release_digest": sha == RELEASE_SHA},
        "class_id_map_equals_pipeline_COCO_IDS": ids == ours,
        "class_names_differing_from_annotations": {i: [names[i], cats[ids[i]]] for i in range(80) if names[i] != cats[ids[i]]},
        "val_images_listed": len(listed), "val_label_files": len(list(labels.glob("*.txt"))),
        "max_boxes_per_val_image": max(len(f.read_text().splitlines()) for f in labels.glob("*.txt")),
        "main_versions": {k: {"main": lock.get(k), "yolo": packages.get(k)} for k in ("torch", "torchvision", "tensorrt", "numpy", "pycocotools", "faster-coco-eval")},
        "packages": len(packages),
    }
    (ROOT / "results/D5a_prep.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
