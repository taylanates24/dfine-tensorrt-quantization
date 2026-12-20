"""EK step 3: the two extra trials of D2c.

  a) where the loss sits, 640:  compare   the activation scales of D2c's two INT8 models tensor by tensor (first image "high": mAP 0.5124,
                                          "typical": 0.5204), ranked by relative change, summed by block
                                swap      "high" model with the scales of some tensors replaced by those of "typical" (top N tensors or a
                                          block), results/EK_d2c_swap_<name>.json; ort / build / eval then measure it
  b) first image, 1920:         choose1920 / quantize1920 / derive1920 / build1920 / eval1920: F1920c's weights and calibration list, only the
                                          first image changes (highest score, median score), D2 final placement, TensorRT build 1, full val2017

Only scales change in a swap, nothing else: the weights, the nodes with Q/DQ and the graph are those of the "high" model.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict

import numpy as np

from common import COCO_DIR, RESULTS_DIR, ROOT, now, repo_commit

EXP = "EK"
HI = "1920x1088"
D2C = {"high": "engines/D2_onnx/dfine-m_int8_encoder-decoder-noattn-nocoord-entropy-n500-first-high.onnx",
       "typical": "engines/D2_onnx/dfine-m_int8_encoder-decoder-noattn-nocoord-entropy-n500-first-typical.onnx"}
SWAP_DIR = ROOT / "engines" / "EK_d2c"


def act_scales(path):
    """quantized tensor -> (scale, [Q and DQ scale initializer names])."""
    import onnx
    from onnx import numpy_helper

    from d2_batch import is_weight

    m = onnx.load(str(ROOT / path))
    init = {t.name: t for t in m.graph.initializer}
    weight = is_weight(m)
    out, quantized = {}, {}
    for n in m.graph.node:
        if n.op_type == "QuantizeLinear":
            quantized[n.output[0]] = n.input[0]
    for n in m.graph.node:
        t = n.input[0] if n.op_type == "QuantizeLinear" else quantized.get(n.input[0]) if n.op_type == "DequantizeLinear" else None
        if t is not None and not weight(t) and n.input[1] in init:
            e = out.setdefault(t, [numpy_helper.to_array(init[n.input[1]]), []])
            e[1].append(n.input[1])
    return m, out


def block(tensor):
    return "/".join(re.sub(r"\d+", "N", tensor).split("/")[2:5])


def compare(args):
    _, hi = act_scales(D2C["high"])
    _, ty = act_scales(D2C["typical"])
    same = sorted(set(hi) & set(ty))
    rows = []
    for t in same:
        a, b = float(np.max(hi[t][0])), float(np.max(ty[t][0]))
        rows.append({"tensor": t, "block": block(t), "scale_high": a, "scale_typical": b, "ratio_typical_over_high": b / a if a else None,
                     "relative_change": abs(b - a) / max(a, b) if max(a, b) else 0.0})
    rows.sort(key=lambda r: -r["relative_change"])
    by = defaultdict(list)
    for r in rows:
        by[r["block"]].append(r["relative_change"])
    out = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "models": D2C, "tensors_high": len(hi), "tensors_typical": len(ty),
           "only_in_high": sorted(set(hi) - set(ty)), "only_in_typical": sorted(set(ty) - set(hi)), "compared": len(rows),
           "relative_change": "|typical - high| / max(typical, high), per-tensor activation scale", "ranked": rows,
           "blocks": {k: {"tensors": len(v), "mean": float(np.mean(v)), "max": float(np.max(v))} for k, v in sorted(by.items(), key=lambda kv: -np.mean(kv[1]))}}
    (RESULTS_DIR / "EK_d2c_scales.json").write_text(json.dumps(out, indent=1) + "\n")
    print(len(rows), "tensors;", sum(r["relative_change"] > 0 for r in rows), "differ")
    for r in rows[:15]:
        print(f"{r['relative_change']:.3f} {r['scale_high']:.5g} {r['scale_typical']:.5g} {r['tensor']}")
    for k, v in list(out["blocks"].items())[:12]:
        print(k, v)


def swap(args):
    import onnx
    from onnx import numpy_helper

    ranked = json.loads((RESULTS_DIR / "EK_d2c_scales.json").read_text())["ranked"]
    if args.top:
        chosen = [r["tensor"] for r in ranked[:args.top]]
    else:
        chosen = [r["tensor"] for r in ranked if re.search(args.match, r["tensor"])]
    m, hi = act_scales(D2C["high"])
    _, ty = act_scales(D2C["typical"])
    init = {t.name: t for t in m.graph.initializer}
    for t in chosen:
        for name in hi[t][1]:
            init[name].CopyFrom(numpy_helper.from_array(ty[t][0].astype(numpy_helper.to_array(init[name]).dtype), name))
    SWAP_DIR.mkdir(parents=True, exist_ok=True)
    path = SWAP_DIR / f"dfine-m_int8_first-high_swap-{args.name}.onnx"
    onnx.save(m, str(path))
    onnx.checker.check_model(str(path))
    import hashlib

    rec = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "name": args.name, "base": D2C["high"], "scales_from": D2C["typical"],
           "rule": f"top {args.top} tensors by relative change" if args.top else f"tensors matching {args.match}", "tensors_swapped": len(chosen),
           "tensors": chosen, "output": os.path.relpath(path, ROOT), "output_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (RESULTS_DIR / f"EK_d2c_swap_{args.name}.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(args.name, len(chosen), "tensors", rec["output"])


def swap_model(name):
    return json.loads((RESULTS_DIR / f"EK_d2c_swap_{name}.json").read_text())["output"]


def ort_eval(args):
    subprocess.run([sys.executable, "scripts/d2_diag.py", swap_model(args.name), "--backend", "ort", "--label", f"onnxruntime swap-{args.name}",
                    "--out", str(RESULTS_DIR / "EK_d2c_ort.jsonl")], cwd=ROOT, check=True)


def build_eval(onnx_path, variant, note, size=640):
    import build_trt
    from d2_engine import with_calib_method

    seen = []
    with_calib_method(build_trt, "entropy", seen)
    build_trt.build(argparse.Namespace(
        onnx=onnx_path, experiment=EXP, model="dfine-m", precision="int8", tf32="on", variant=variant, builds=1, quant_method="modelopt-onnx-ptq",
        calib_images=500, profile_iters=0, clock_mode="locked", lock_mhz=2505, note=note), 1)
    side = ROOT / "engines" / f"{seen[0]}.json"
    side.write_text(json.dumps(json.loads(side.read_text()) | {"calib_method": "entropy"}, indent=1) + "\n")
    import eval_coco
    from d2_engine import with_calib_method as wc

    wc(eval_coco, "entropy")
    if size == 1920:
        import d4_run

        d4_run.use_1920_preprocess(eval_coco)
    sys.argv = ["eval_coco.py", "--backend", "tensorrt", "--engine", f"engines/{seen[0]}.engine", "--experiment", EXP, "--precision", "int8", "--tf32", "on",
                "--note", note]
    eval_coco.main()


def trt_swap(args):
    rec = json.loads((RESULTS_DIR / f"EK_d2c_swap_{args.name}.json").read_text())
    build_eval(rec["output"], f"d2c-swap-{args.name}", f"D2c first-high model with the scales of {rec['tensors_swapped']} tensors ({rec['rule']}) from first-typical, "
               f"record results/EK_d2c_swap_{args.name}.json, output sha256 {rec['output_sha256']}.")


# ---- b) 1920

FP32_1920 = "engines/F1920c/dfine-m_1920x1088_f1920_fp32.onnx"
LIST = RESULTS_DIR / "D2_image_lists" / "train2017_seed0_n500.json"
CHOICE = RESULTS_DIR / "EK_d2c1920_first_images.json"
FINAL_1920 = "encoder-decoder-noattn-nocoord-entropy-n500"


def tag1920(first):
    return f"f1920-{HI}-entropy-n500-first-{first}"


def final1920(first):
    return f"f1920-{HI}-{FINAL_1920}-first-{first}"


def choose1920(_):
    import onnxruntime as ort
    from PIL import Image

    from d2b_run import preprocess

    ort.preload_dlls()
    s = ort.InferenceSession(str(ROOT / FP32_1920), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert s.get_providers()[0] == "CUDAExecutionProvider"
    names, top = json.loads(LIST.read_text())["files"], []
    for n in names:
        with Image.open(COCO_DIR / "train2017" / n) as img:
            logits = s.run(["pred_logits"], {"images": preprocess(img)[None].numpy()})[0]
        top.append(float(1 / (1 + np.exp(-logits.max()))))
    order = sorted(range(len(names)), key=lambda i: (top[i], names[i]))
    pick = {"high": order[-1], "typical": order[len(order) // 2]}
    out = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "list": str(LIST.relative_to(ROOT)),
           "score": f"highest class score of the image, F1920 FP32 model, {HI}", "model": FP32_1920,
           "f1920c_first": {"index": 0, "file": names[0], "score": top[0], "rank_from_below": order.index(0) + 1},
           **{k: {"index": i, "file": names[i], "score": top[i], "rank_from_below": order.index(i) + 1} for k, i in pick.items()}, "scores": dict(zip(names, top))}
    CHOICE.write_text(json.dumps(out, indent=1) + "\n")
    print({k: out[k] for k in ("f1920c_first", "high", "typical")})


def quantize1920(args):
    import d2_quantize
    import f1920c_run
    from d2b_run import preprocess

    info = f1920c_run.check_fp32()
    chosen = json.loads(CHOICE.read_text())[args.first]

    def check_source(path):
        if f1920c_run.sha(ROOT / path) != info["sha256"]:
            raise SystemExit(f"{path} is not the exported file")
        return info["sha256"]

    original = d2_quantize.save_list

    def reordered(n, seed):
        names, path = original(n, seed)
        return [names[chosen["index"]], *(x for i, x in enumerate(names) if i != chosen["index"])], path

    d2_quantize.check_source, d2_quantize.preprocess, d2_quantize.save_list = check_source, preprocess, reordered
    sys.argv = ["d2_quantize.py", "--onnx", FP32_1920, "--method", "entropy", "--images", "500", "--experiment", EXP, "--tag", tag1920(args.first)]
    d2_quantize.main()
    path = RESULTS_DIR / f"{EXP}_quantize_{tag1920(args.first)}.json"
    r = json.loads(path.read_text()) | {"first_image": chosen["file"], "order": "the image_list with first_image moved to the front"}
    path.write_text(json.dumps(r, indent=1) + "\n")


def derive1920(args):
    d2 = json.loads((RESULTS_DIR / f"F1920c_quantize_f1920-{HI}-{FINAL_1920}.json").read_text())
    subprocess.run([sys.executable, "scripts/d2_derive.py", "--base", f"{EXP}_quantize_{tag1920(args.first)}.json", "--experiment", EXP, "--tag", final1920(args.first),
                    "--strip", *d2["stripped_patterns"]], cwd=ROOT, check=True)


def trt1920(args):
    rec = json.loads((RESULTS_DIR / f"{EXP}_quantize_{final1920(args.first)}.json").read_text())
    build_eval(rec["output"], final1920(args.first), f"F1920 weights, input {HI}, D2 final placement, calibration list of F1920c with the first image replaced "
               f"({args.first}: {json.loads(CHOICE.read_text())[args.first]['file']}), record results/{EXP}_quantize_{final1920(args.first)}.json.", size=1920)


def main():
    steps = {"compare": compare, "swap": swap, "ort": ort_eval, "trt": trt_swap, "choose1920": choose1920, "quantize1920": quantize1920,
             "derive1920": derive1920, "trt1920": trt1920}
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=steps)
    p.add_argument("--name")
    p.add_argument("--top", type=int, default=0)
    p.add_argument("--match", default="")
    p.add_argument("--first", choices=["high", "typical"])
    args = p.parse_args()
    steps[args.step](args)


if __name__ == "__main__":
    main()
