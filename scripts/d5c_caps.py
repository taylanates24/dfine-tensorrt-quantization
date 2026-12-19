# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5c: does the INT8 cap on YOLO26m's scores depend on the number of calibration images and on who exports?

  python scripts/d5c_caps.py      (main environment, CPU, reads ONNX files only)

For every INT8 model at hand: the largest value each Q/DQ pair on the head's score path can hold, 127 x scale. The lowest
one caps every score. Models: D5's Ultralytics recipe with 8 to 500 calibration images (timing trials and the n500 model)
at both sizes, and Ultralytics main's own exports of D5c (500 images at 640x640, 16 at 1088x1920). Writes results/D5c_caps.json.
"""

import json
import re
from pathlib import Path

import onnx
from onnx import numpy_helper

from common import RESULTS_DIR, ROOT, now

ULTRA = Path.home() / "projects/dfine-tensorrt-quantization/data/ultralytics_pr"


def caps(path):
    g = onnx.load(str(path), load_external_data=False).graph
    init = {i.name: i for i in g.initializer}
    const = {n.output[0]: n.attribute[0].t for n in g.node if n.op_type == "Constant" and n.attribute}
    out = {}
    for n in g.node:
        t = n.input[0] if n.input else ""
        if n.op_type == "QuantizeLinear" and t.startswith("/model.23/") and "cv" not in t.split("/")[2]:
            s = init[n.input[1]] if n.input[1] in init else const[n.input[1]]
            out[t] = 127 * float(numpy_helper.to_array(s).max())
    return out


def main():
    rows = []
    for p in sorted((ROOT / "engines" / "D5").glob("yolo26m_*_int8-ultralytics-n*.onnx")):
        size, n = re.match(r"yolo26m_(\d+x\d+)_int8-ultralytics-n(\d+)", p.name).groups()
        rows.append({"source": "D5, Ultralytics 8.4.242 recipe", "size": size, "images": int(n), "file": p.name, "caps": caps(p)})
    for size, n in (("640", 500), ("1920", 16)):
        p = ULTRA / f"main_{size}" / "yolo26m.int8.onnx"
        rows.append({"source": "Ultralytics main export", "size": {"640": "640x640", "1920": "1088x1920"}[size], "images": n, "file": f"main_{size}/{p.name}", "caps": caps(p)})
    for r in rows:
        r["score_cap"] = min(r["caps"].values())
    rows.sort(key=lambda r: (r["source"], r["size"], r["images"]))
    for r in rows:
        print(r["source"], r["size"], r["images"], round(r["score_cap"], 4), {k.split("/")[-1]: round(v, 3) for k, v in r["caps"].items()})
    (RESULTS_DIR / "D5c_caps.json").write_text(json.dumps({"date": now().isoformat(timespec="seconds"), "models": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
