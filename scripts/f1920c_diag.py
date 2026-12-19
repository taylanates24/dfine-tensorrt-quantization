"""F1920c diagnosis: where the INT8 loss at 1920x1088 comes from (more than 1 point against FP16). D2's method: variants of the
D2 final model with one part back in FP16, made by d2_derive.py from the same 500-image calibration, so the scales of the
remaining nodes do not change. One TensorRT build and the full val2017 mAP of each. At most 3 variants.

  python scripts/f1920c_diag.py --name encoder-only --strip '/model/decoder/'
Records results/F1920c_diag_quantize_<tag>.json, rows results/F1920c_diag.jsonl. --list prints the quantized nodes by block.
"""

import argparse
import json
import re
import sys
from collections import Counter

import f1920c_run as run
from common import RESULTS_DIR, ROOT

EXP = "F1920c_diag"


def nodes():
    return json.loads((RESULTS_DIR / f"{run.EXP}_quantize_{run.TAG_FINAL}.json").read_text())["nodes_selected_names"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name")
    p.add_argument("--strip", nargs="+", default=[])
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    if args.list:
        for k, n in sorted(Counter("/".join(re.sub(r"\d+", "N", x).split("/")[2:5]) for x in nodes()).items()):
            print(n, k)
        return
    import build_trt
    import d4_run
    import eval_coco
    from d2_engine import with_calib_method

    tag = f"f1920-{run.HI}-diag-{args.name}"
    record = RESULTS_DIR / f"{EXP}_quantize_{tag}.json"
    if not record.exists():
        run.py("scripts/d2_derive.py", "--base", f"{run.EXP}_quantize_{run.TAG_FULL}.json", "--strip", *run.D2_STRIP, *args.strip, "--tag", tag,
               "--experiment", EXP)
    rec = json.loads(record.read_text())
    if run.sha(ROOT / rec["output"]) != rec["output_sha256"]:
        raise SystemExit("model changed")
    seen = []
    with_calib_method(build_trt, "entropy", seen)
    build_trt.build(argparse.Namespace(
        onnx=rec["output"], experiment=EXP, model="dfine-m", precision="int8", tf32="on", variant=tag, builds=1, quant_method="modelopt-onnx-ptq",
        calib_images=500, profile_iters=0, clock_mode="locked", lock_mhz=run.LOCK_MHZ,
        note=f"F1920 weights, diagnosis: D2 final without Q/DQ on {args.strip}, {rec['nodes_selected']} quantized nodes."), 1)
    side = ROOT / "engines" / f"{seen[0]}.json"
    side.write_text(json.dumps(json.loads(side.read_text()) | {"calib_method": "entropy"}, indent=1) + "\n")
    with_calib_method(eval_coco, "entropy")
    d4_run.use_1920_preprocess(eval_coco)
    sys.argv = ["eval_coco.py", "--backend", "tensorrt", "--engine", f"engines/{seen[0]}.engine", "--experiment", EXP, "--precision", "int8",
                "--tf32", "on", "--note", f"F1920 weights, diagnosis {args.name}: no Q/DQ on {args.strip}."]
    eval_coco.main()


if __name__ == "__main__":
    main()
