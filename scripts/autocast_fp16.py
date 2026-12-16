"""Convert the FP32 ONNX model to FP16 with ModelOpt AutoCast and record which nodes stay in FP32 and why.

--data real    preprocessed train2017 images, the first --images of the fixed-seed list (scripts/selection.py).
               With the defaults (128 images, seed 0) this is the project's FP16 reference, see docs/protocol.md.
--data random  AutoCast's own random input, one batch in [-1, 1] with its fixed seed

Everything else is identical. The model is converted with keep_io_types, so every engine takes and returns FP32
tensors and differs only inside. calibrate_per_node runs the reference model node by node: the default mode keeps
every tensor of every image in RAM, which does not fit for this many images.

The lists come from AutoCast itself: the rule log gives the reason, and the final lists are read where AutoCast
hands them to its converter. The wrappers only record, they do not change any decision.
"""

import argparse
import hashlib
import json
import logging
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from PIL import Image

import modelopt
from modelopt.onnx.autocast import convert as ac
from modelopt.onnx.autocast.logging_config import logger as ac_logger
from modelopt.onnx.autocast.precisionconverter import PrecisionConverter

from common import COCO_DIR, RESULTS_DIR, ROOT, now, repo_commit
from pipeline import preprocess
from selection import pick


class ReasonLog(logging.Handler):
    """Collects 'Skipping node <name>: <reason>' messages."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.reasons = {}

    def emit(self, record):
        m = re.match(r"Skipping node (.+?): (.*)", record.getMessage())
        if m:
            self.reasons[m.group(1)] = m.group(2)


def calibration_dir(n, seed):
    """One .npz per image, so AutoCast treats each image as its own batch."""
    d = ROOT / "data" / "calib" / f"autocast_seed{seed}_n{n}"
    d.mkdir(parents=True, exist_ok=True)
    names = pick("train2017", n, seed)
    for i, name in enumerate(names):
        out = d / f"{i:04d}_{Path(name).stem}.npz"
        if not out.exists():
            with Image.open(COCO_DIR / "train2017" / name) as img:
                np.savez(out, images=preprocess(img)[None].numpy())
    if len(list(d.glob("*.npz"))) != n:
        raise SystemExit(f"{d} holds files that are not in the list")
    return d, names


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", default="engines/dfine-m_fp32.onnx")
    p.add_argument("--data", choices=["real", "random"], required=True)
    p.add_argument("--images", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--experiment", required=True)
    args = p.parse_args()

    settings = {
        "low_precision_type": "fp16", "keep_io_types": True, "calibrate_per_node": True, "providers": ["cpu"],
        "data_max": ac.DEFAULT_DATA_MAX, "init_max": float(ac.DEFAULT_INIT_MAX),
    }
    files, calib = None, None
    if args.data == "real":
        calib, files = calibration_dir(args.images, args.seed)

    log = ReasonLog()
    ac_logger.setLevel(logging.INFO)
    ac_logger.addHandler(log)
    lists = {}

    def recording_filter(self, high, low):
        lists["by_rules"] = list(high)
        out = original_filter(self, high, low)
        lists["final"] = list(out[0])
        lists["op_types"] = {n.name: n.op_type for n in self.model.graph.node}
        return out

    original_filter = PrecisionConverter._filter_unsupported_op_types
    PrecisionConverter._filter_unsupported_op_types = recording_filter

    t0 = time.perf_counter()
    model = ac.convert_to_mixed_precision(args.onnx, calibration_data=str(calib) if calib else None, **settings)
    seconds = time.perf_counter() - t0

    name = "autocast" if args.data == "real" else "autocast_random"
    out = ROOT / "engines" / f"dfine-m_fp16_{name}.onnx"
    onnx.save(model, out)
    onnx.checker.check_model(str(out))

    high = lists["final"]
    nodes = [
        {"node": n, "op_type": lists["op_types"].get(n),
         "reason": log.reasons.get(n, "op type or its ONNX schema has no FP16 support")}
        for n in high
    ]
    kind = lambda r: ("value above data_max" if "reference IO" in r else
                      "initializer above init_max" if "initializer" in r else
                      "no FP16 support" if "no FP16" in r else r)
    total = len(lists["op_types"])
    result = {
        "date": now().isoformat(timespec="seconds"),
        "repo_commit": repo_commit(),
        "modelopt": modelopt.__version__,
        "input_onnx_sha256": hashlib.sha256((ROOT / args.onnx).read_bytes()).hexdigest(),
        "output": str(out.relative_to(ROOT)),
        "output_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "opset": {o.domain or "ai.onnx": o.version for o in model.opset_import},
        "settings": settings,
        "data": args.data,
        "calibration": {"split": "train2017", "seed": args.seed, "images": args.images, "files": files}
        if files else "AutoCast random input, one batch, values in [-1, 1]",
        "seconds": seconds,
        "nodes_total": total,
        "nodes_fp32": len(high),
        "nodes_fp16": total - len(high),
        "casts_in_output": sum(n.op_type == "Cast" for n in model.graph.node),
        "fp32_by_reason": dict(Counter(kind(n["reason"]) for n in nodes)),
        "fp32_by_op_type": dict(Counter(n["op_type"] for n in nodes).most_common()),
        "fp32_nodes": nodes,
    }
    path = RESULTS_DIR / f"{name}_{args.experiment}.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("fp32_nodes", "calibration")}, indent=1))


if __name__ == "__main__":
    main()
