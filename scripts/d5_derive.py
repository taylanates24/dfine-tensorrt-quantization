# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5: the 1088x1920 INT8 configuration at 640x640, for its accuracy. Main environment, CPU.

  python scripts/d5_derive.py --variant entropy|ultralytics [--images 500] [--dry-run]

ModelOpt leaves the two MatMuls of an attention block without Q/DQ when its sequence length is above 512 (INT8,
modelopt/onnx/quantization/graph_selection.py, find_nodes_from_mha_to_exclude). At 1088x1920 this happens to the
attention blocks of model.10 and model.22, at 640x640 it does not, so the two sizes get different INT8 configurations.
Accuracy is measured at 640x640 only, so the 1088x1920 configuration is made at 640x640 without calibrating again, as
D2 derived its variants (scripts/d2_derive.py): the nodes that read a DequantizeLinear in the 1088x1920 model keep their
Q/DQ, all others lose it, and the scales stay those of the 640x640 model. Taking the list from the 1088x1920 model, not
only the four MatMuls away, matters: the attention's V tensor has a Q/DQ pair before a Reshape at 640x640, which D2's rule
keeps (the Reshape still reads it) and the 1088x1920 model does not have.

Checks: the derived model leaves exactly the nodes of the 1088x1920 model without Q/DQ, quantizes exactly its tensors
(node and tensor names are the same in both sizes, results/D5_export.json), and every remaining QuantizeLinear has the
same scale as in the 640x640 model.
Writes engines/D5/yolo26m_640x640_int8-<variant>-attnfp16-n<N>.onnx and results/D5_derive_<variant>_n<N>.json.
"""

import argparse
import hashlib
import json

import onnx

from common import RESULTS_DIR, ROOT, now, repo_commit
from d2_derive import compare, derive
from d5_quantize import summary
from d5_yolo import CALIB_IMAGES, onnx_path, tag


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["entropy", "ultralytics"], required=True)
    p.add_argument("--images", type=int, default=CALIB_IMAGES, help="calibration images of the two models, the trials' only for a check")
    p.add_argument("--dry-run", action="store_true", help="derive and check, write nothing")
    args = p.parse_args()
    rec = {s: json.loads((RESULTS_DIR / f"D5_quantize_{args.variant}_{tag(s)}_n{args.images}.json").read_text()) for s in ("640", "1920")}
    small, big = set(rec["640"]["nodes_without_qdq"]), set(rec["1920"]["nodes_without_qdq"])
    strip = sorted(big - small)
    if not strip or small - big:
        raise SystemExit(f"unexpected lists: only at 1920 {sorted(big - small)}, only at 640 {sorted(small - big)}")
    source = ROOT / rec["640"]["output"]
    if sha(source) != rec["640"]["output_sha256"]:
        raise SystemExit(f"{source} is not the file of its record")
    base = onnx.load(str(source))
    model = onnx.load(str(source))
    big_model = onnx.load(str(ROOT / rec["1920"]["output"]))
    dq = {n.output[0] for n in big_model.graph.node if n.op_type == "DequantizeLinear"}
    keep = {n.name for n in big_model.graph.node if n.op_type not in ("QuantizeLinear", "DequantizeLinear") and dq.intersection(n.input)}
    removed = derive(model, keep)
    got = summary(model)
    same_list = set(got["nodes_without_qdq"]) == big
    scales = compare(base, model)
    tensors = compare(big_model, model)
    same_tensors = not tensors["only_in_first"] and not tensors["only_in_second"]
    checks = {"nodes_without_qdq_equal_1920": same_list, "quantized_tensors_equal_1920": same_tensors,
              "different_scales_from_640": scales["different_scales"], "quantized_tensors_640_derived_1920": [
                  scales["quantized_tensors"][0], scales["quantized_tensors"][1], tensors["quantized_tensors"][0]],
              "only_in_derived_vs_640": scales["only_in_second"]}
    print(json.dumps({"strip": strip, "qdq_pairs_removed": removed, "checks": checks}, indent=1))
    if not same_list or not same_tensors or scales["different_scales"] or scales["only_in_second"]:
        raise SystemExit("check failed, nothing written")
    if args.dry_run:
        return
    out = onnx_path("640", f"int8-{args.variant}-attnfp16-n{args.images}")
    onnx.save(model, str(out))
    onnx.checker.check_model(str(out))
    record = {
        "date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "variant": args.variant, "size": tag("640"),
        "derived_from": str(source.relative_to(ROOT)), "base_sha256": rec["640"]["output_sha256"],
        "node_list_from": rec["1920"]["output"], "stripped_nodes": strip, "qdq_pairs_removed": removed,
        "settings": "Q/DQ kept on the nodes that read a DequantizeLinear in the 1088x1920 model, taken away elsewhere; scales of the 640x640 model, not calibrated again (d2_derive.derive)",
        "checks": checks, "output": str(out.relative_to(ROOT)), "output_sha256": sha(out), **got,
    }
    path = RESULTS_DIR / f"D5_derive_{args.variant}_n{args.images}.json"
    path.write_text(json.dumps(record, indent=1) + "\n")
    print(path)


if __name__ == "__main__":
    main()
