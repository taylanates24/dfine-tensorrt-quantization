# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5: the quantized score path of YOLO26m's head in the INT8 Q/DQ models.

The attention check of 2026-12-18 found no detection with score >= 0.5 at 1088x1920 for both INT8 models, in ONNX
Runtime and TensorRT alike. ModelOpt puts Q/DQ on tensors of the head's score path (model.23: ReduceMax, GatherElements,
Flatten, which carry the class scores after the sigmoid). An INT8 tensor holds at most (127 - zero_point) x scale, so
that value caps every score the model can output. This lists every QuantizeLinear of model.23 outside its conv branches
(cv*), with scale, zero point and the largest value it can hold, for every D5 INT8 model.

  python scripts/d5_head_scales.py      (main environment, reads engines/D5/*.onnx without their weights)
Output: results/D5_head_scales.json
"""

import json

import onnx
from onnx import numpy_helper

from common import RESULTS_DIR, ROOT, now
from d5_run import CONFIGS
from d5_yolo import onnx_path

OUT = RESULTS_DIR / "D5_head_scales.json"


def head_q(path):
    m = onnx.load(path, load_external_data=False)
    init = {i.name: i for i in m.graph.initializer}
    out = []
    for n in m.graph.node:
        if n.op_type != "QuantizeLinear":
            continue
        name = n.input[0]
        if not name.startswith("/model.23/") or "cv" in name.split("/")[2]:
            continue
        scale = numpy_helper.to_array(init[n.input[1]]) if n.input[1] in init else None
        zp = numpy_helper.to_array(init[n.input[2]]) if len(n.input) > 2 and n.input[2] in init else None
        if scale is None or scale.size != 1:
            out.append({"tensor": name, "scale": None, "note": "scale not a single constant"})
            continue
        z = int(zp) if zp is not None else 0
        dtype = str(zp.dtype) if zp is not None else "uint8 (no zero point given)"
        top = (127 if zp is None or zp.dtype.kind == "i" else 255) - z
        out.append({"tensor": name, "scale": float(scale), "zero_point": z, "zero_point_dtype": dtype, "max_value": top * float(scale)})
    return out


def main():
    rows = []
    for config, c in CONFIGS.items():
        if c["precision"] != "int8":
            continue
        for size in ("640", "1920"):
            if c.get("derived") and size != "640":
                continue
            path = onnx_path(size, c["onnx"])
            q = head_q(path)
            rows.append({"config": config, "size": size, "onnx": str(path.relative_to(ROOT)), "score_path_q": q,
                         "score_cap": min((x["max_value"] for x in q if x.get("max_value") is not None), default=None)})
            print(config, size, rows[-1]["score_cap"], [x["tensor"] for x in q])
    OUT.write_text(json.dumps({"date": now().isoformat(timespec="seconds"), "models": rows}, indent=1) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
