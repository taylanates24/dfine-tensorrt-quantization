"""D2c: does D-FINE-M's INT8 result depend on which calibration image comes first?

D5c found that ONNX Runtime's entropy calibration builds each histogram over the range of the first image, so that image
has a say in every threshold (reports/D5c_2026-12-19.md, 5). D2's INT8 models all started with the same image. Here the
D2 final configuration is calibrated again with the same 500 images and only another image in front (Taylan, 2026-12-19).

  choose                 highest class score of D-FINE-M FP32 (ONNX Runtime, CUDA) on each of D2's 500 images. Two first
                         images by a rule fixed beforehand: "high" has the highest score of all, "typical" the median one.
                         results/D2c_first_images.json
  quantize --first high  d2_quantize.py in this process with that image moved to the front, everything else as D2;
                         then the record gets the first image. results/D2c_quantize_entropy-n500-first-<x>.json
  derive --first high    D2 final from it (d2_derive.py with D2's patterns)
  build, eval, ort       1 TensorRT build at the locked clock and its val2017 mAP (results/D2c.jsonl); mAP of the Q/DQ model
                         in ONNX Runtime with the CUDA provider (d2_diag.py, results/D2c_ort.jsonl), which has no build noise
  all                    every step for both images, each GPU step under scripts/gpu_run.sh after a check of the space on C:
"""

import argparse
import json
import subprocess
import sys

from common import COCO_DIR, RESULTS_DIR, ROOT, now, repo_commit

FINAL = "encoder-decoder-noattn-nocoord-entropy-n500"
LIST = RESULTS_DIR / "D2_image_lists" / "train2017_seed0_n500.json"
CHOICE = RESULTS_DIR / "D2c_first_images.json"


def tag(first):
    return f"entropy-n500-first-{first}"


def final(first):
    return f"{FINAL}-first-{first}"


def choose(_):
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    from pipeline import preprocess

    ort.preload_dlls()
    s = ort.InferenceSession(str(ROOT / "engines/dfine-m_fp32.onnx"), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert s.get_providers()[0] == "CUDAExecutionProvider"
    names, top = json.loads(LIST.read_text())["files"], []
    for n in names:
        with Image.open(COCO_DIR / "train2017" / n) as img:
            logits = s.run(["pred_logits"], {"images": preprocess(img)[None].numpy()})[0]
        top.append(float(1 / (1 + np.exp(-logits.max()))))
    order = sorted(range(len(names)), key=lambda i: (top[i], names[i]))
    pick = {"high": order[-1], "typical": order[len(order) // 2]}
    out = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "list": str(LIST.relative_to(ROOT)), "score": "highest class score of the image, FP32, 640x640",
           "d2": {"index": 0, "file": names[0], "score": top[0], "rank_from_below": order.index(0) + 1},
           **{k: {"index": i, "file": names[i], "score": top[i], "rank_from_below": order.index(i) + 1} for k, i in pick.items()}, "scores": dict(zip(names, top))}
    CHOICE.write_text(json.dumps(out, indent=1) + "\n")
    print({k: out[k] for k in ("d2", "high", "typical")})


def quantize(args):
    import d2_quantize

    chosen = json.loads(CHOICE.read_text())[args.first]
    original = d2_quantize.save_list

    def reordered(n, seed):
        names, path = original(n, seed)
        return [names[chosen["index"]], *(x for i, x in enumerate(names) if i != chosen["index"])], path

    d2_quantize.save_list = reordered
    sys.argv = ["d2_quantize.py", "--method", "entropy", "--images", "500", "--experiment", "D2c", "--tag", tag(args.first)]
    d2_quantize.main()
    path = RESULTS_DIR / f"D2c_quantize_{tag(args.first)}.json"
    r = json.loads(path.read_text()) | {"first_image": chosen["file"], "order": "the image_list with first_image moved to the front"}
    path.write_text(json.dumps(r, indent=1) + "\n")


def derive(args):
    d2 = json.loads((RESULTS_DIR / f"D2_kademeli_quantize_{FINAL}.json").read_text())
    subprocess.run([sys.executable, "scripts/d2_derive.py", "--base", f"D2c_quantize_{tag(args.first)}.json", "--experiment", "D2c", "--tag", final(args.first),
                    "--strip", *d2["stripped_patterns"]], cwd=ROOT, check=True)


def model(first):
    return f"engines/D2_onnx/dfine-m_int8_{final(first)}.onnx"


def build(args):
    subprocess.run([sys.executable, "scripts/build_trt.py", model(args.first), "--experiment", "D2c", "--precision", "int8", "--tf32", "on", "--variant", final(args.first),
                    "--builds", "1", "--clock-mode", "locked", "--lock-mhz", "2505", "--quant-method", "modelopt-onnx-ptq", "--calib-method", "entropy", "--calib-images", "500"],
                   cwd=ROOT, check=True)


def evaluate(args):
    engine = sorted((ROOT / "engines").glob(f"D2c_dfine-m_int8_tf32-on-{final(args.first)}-b1_trt-build_*.engine"))[-1]
    subprocess.run([sys.executable, "scripts/eval_coco.py", "--backend", "tensorrt", "--engine", str(engine.relative_to(ROOT)), "--precision", "int8", "--tf32", "on",
                    "--experiment", "D2c"], cwd=ROOT, check=True)


def ort_eval(args):
    subprocess.run([sys.executable, "scripts/d2_diag.py", model(args.first), "--backend", "ort", "--label", "onnxruntime", "--out", str(RESULTS_DIR / "D2c_ort.jsonl")], cwd=ROOT, check=True)


def everything(_):
    me = [sys.executable, "scripts/d2c_run.py"]

    def gpu(*a):
        name = "-".join(x for x in a if not x.startswith("--"))
        check = f"scripts/disk_check.sh {name} results/D2c_disk.jsonl && exec \"$@\""
        print(now().strftime("%H:%M:%S"), name, flush=True)
        subprocess.run(["scripts/gpu_run.sh", "bash", "-c", check, "_", *me, *a], cwd=ROOT, check=True)

    if not CHOICE.exists():
        gpu("choose")
    for first in ("high", "typical"):
        if not (RESULTS_DIR / f"D2c_quantize_{tag(first)}.json").exists():
            gpu("quantize", "--first", first)
        subprocess.run([*me, "derive", "--first", first], cwd=ROOT, check=True)
        for step in ("build", "eval", "ort"):
            gpu(step, "--first", first)
    print("all done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["choose", "quantize", "derive", "build", "eval", "ort", "all"])
    p.add_argument("--first", choices=["high", "typical"])
    a = p.parse_args()
    {"choose": choose, "quantize": quantize, "derive": derive, "build": build, "eval": evaluate, "ort": ort_eval, "all": everything}[a.step](a)
