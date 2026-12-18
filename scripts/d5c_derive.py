# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5c: where YOLO26m's INT8 loss comes from. Block variants of the main INT8 model, without calibrating again. Main
environment, CPU.

  python scripts/d5c_derive.py [--dry-run]

Base: int8-ultralytics+score-fp16 (D5b, "Ultralytics recipe + score fix"), at 640x640 and 1088x1920. A variant leaves one
block in float: every node of the block that reads a DequantizeLinear reads its float source instead (d2_derive.derive,
D2's rule: weighted nodes of the block lose their Q/DQ, Q/DQ pairs nobody reads any more go away). All other nodes and every
scale stay as in the base. ModelOpt is not called; the base files are only read.

Blocks, from ultralytics/cfg/models/26/yolo26.yaml (8.4.242) and the ONNX node names /model.<i>/:
  backbone  model.0-9   Conv, C3k2 and SPPF of the backbone, its attention block excluded
  c2psa     model.10    C2PSA, the backbone's attention block
  neck      model.11-22 the FPN/PAN part of the yaml's head section; model.22's C3k2 has an attention block of its own
  head      model.23    Detect, whatever Q/DQ the base still has there (the recipe keeps its 6 output convolutions and D5b
                        its score path in float)
Parts of a block, for the second round (at most 4, only for the block with the largest loss):
  backbone  b-p2 model.0-2, b-p3 model.3-4, b-p4 model.5-6, b-p5 model.7-9
  neck      n-td4 model.11-13, n-td3 model.14-16, n-bu4 model.17-19, n-bu5 model.20-22
  head      h-box one2one_cv2 (box branch), h-cls one2one_cv3 (class branch)
  c2psa     c-attn its attention (model.10/m/m.0/attn), c-rest the rest of model.10
Names: int8-ultralytics+score-fp16+<block>-fp16.
Writes engines/D5/yolo26m_<HxW>_int8-ultralytics+score-fp16+<block>-fp16-n500.onnx and results/D5c_derive.json.
"""

import argparse
import hashlib
import json
import re

import onnx

from common import RESULTS_DIR, ROOT, now, repo_commit
from d2_derive import compare, derive
from d5_quantize import summary
from d5_yolo import CALIB_IMAGES, onnx_path, tag

BASE = "int8-ultralytics+score-fp16"
r = lambda a, b: [f"/model.{i}/" for i in range(a, b + 1)]
BLOCKS = {
    "backbone": r(0, 9), "c2psa": r(10, 10), "neck": r(11, 22), "head": r(23, 23),
    "b-p2": r(0, 2), "b-p3": r(3, 4), "b-p4": r(5, 6), "b-p5": r(7, 9),
    "n-td4": r(11, 13), "n-td3": r(14, 16), "n-bu4": r(17, 19), "n-bu5": r(20, 22),
    "h-box": ["/model.23/one2one_cv2"], "h-cls": ["/model.23/one2one_cv3"],
    "c-attn": ["/model.10/m/m.0/attn/"], "c-rest": None,  # c-rest: model.10 minus c-attn
}
MAIN = ["backbone", "c2psa", "neck", "head"]
PARTS = {"backbone": ["b-p2", "b-p3", "b-p4", "b-p5"], "neck": ["n-td4", "n-td3", "n-bu4", "n-bu5"],
         "head": ["h-box", "h-cls"], "c2psa": ["c-attn", "c-rest"]}


def config(block):
    return f"{BASE}+{block}-fp16"


def in_block(name, block):
    if block == "c-rest":
        return name.startswith("/model.10/") and not in_block(name, "c-attn")
    return any(name.startswith(p) for p in BLOCKS[block])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dq_readers(model):
    g = model.graph
    dq = {n.output[0] for n in g.node if n.op_type == "DequantizeLinear"}
    return {n.name for n in g.node if n.op_type not in ("QuantizeLinear", "DequantizeLinear") and dq.intersection(n.input)}


def variant(base_path, block):
    model = onnx.load(str(base_path))
    base = onnx.load(str(base_path))
    before = dq_readers(model)
    block_nodes = {n.name for n in model.graph.node if in_block(n.name, block)}
    keep = before - block_nodes
    removed = derive(model, keep)
    after = dq_readers(model)
    scales = compare(base, model)
    lost = sorted(before - after)
    checks = {"outside_block_unchanged": sorted(before - block_nodes) == sorted(after - block_nodes),
              "block_nodes_reading_dq": sorted(after & block_nodes),  # non-weighted nodes whose DQ a kept node also reads
              "different_scales_from_base": scales["different_scales"], "only_in_variant": scales["only_in_second"]}
    ok = checks["outside_block_unchanged"] and not scales["different_scales"] and not scales["only_in_second"] and lost
    info = {"block": block, "config": config(block), "block_nodes": len(block_nodes), "nodes_quantized_in_block_before": len(before & block_nodes),
            "nodes_made_float": len(lost), "nodes_made_float_names": lost, "qdq_pairs_removed": removed,
            "quantized_tensors_base_variant": scales["quantized_tensors"], "checks": checks}
    return model, info, ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--blocks", nargs="+", default=MAIN, choices=list(BLOCKS))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    d5b = json.loads((RESULTS_DIR / "D5b_derive.json").read_text())
    path = RESULTS_DIR / "D5c_derive.json"
    record = json.loads(path.read_text()) if path.exists() else {"variants": []}
    for size in ("640", "1920"):
        base_path = onnx_path(size, f"{BASE}-n{CALIB_IMAGES}")
        src = [v for m in d5b["models"] if m["recipe"] == "ultralytics" and m["size"] == tag(size) for v in m["variants"] if v["variant"] == BASE]
        if len(src) != 1 or sha(base_path) != src[0]["output_sha256"]:
            raise SystemExit(f"{base_path} is not the file of results/D5b_derive.json")
        for block in args.blocks:
            model, info, ok = variant(base_path, block)
            out = onnx_path(size, f"{config(block)}-n{CALIB_IMAGES}")
            print(tag(size), json.dumps({k: v for k, v in info.items() if k != "nodes_made_float_names"}))
            if not ok:
                raise SystemExit(f"check failed for {block} at {tag(size)}, nothing written")
            if args.dry_run:
                continue
            onnx.save(model, str(out))
            onnx.checker.check_model(str(out))
            s = summary(model)
            record["variants"] = [v for v in record["variants"] if not (v["block"] == block and v["size"] == tag(size))]
            record["variants"].append({"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "size": tag(size),
                                       "base": str(base_path.relative_to(ROOT)), "base_sha256": src[0]["output_sha256"],
                                       "block_prefixes": BLOCKS[block] or "model.10 minus c-attn", **info,
                                       "output": str(out.relative_to(ROOT)), "output_sha256": sha(out),
                                       "QuantizeLinear": s["QuantizeLinear"], "quantizable_type_nodes_without_qdq": s["quantizable_type_nodes_without_qdq"]})
    if not args.dry_run:
        record["settings"] = ("nodes of the block read the float source of their DequantizeLinear (d2_derive.derive); "
                              "base int8-ultralytics+score-fp16 of D5b; no calibration, scales unchanged")
        path.write_text(json.dumps(record, indent=1) + "\n")
        print(path)


if __name__ == "__main__":
    main()
