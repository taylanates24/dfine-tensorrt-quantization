# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""R1: the detection scores of YOLO26m's engines at 1088x1920, for docs/figures/yolo_scores_1920.

  source scripts/d5a_env.sh && python scripts/r1_yolo_scores.py --engines <folder with the D5 engines>
  (.condaenv-yolo, under scripts/gpu_run.sh)

Build 1 of three D5/D5b configurations: FP16, the Ultralytics recipe (its scores are capped at 0.333 by the INT8 range of
the head's score selection, results/D5_head_scales.json) and the recipe with the score fix. The 100 val2017 images, the
pre-processing and the decoding are those of the attention check (d5_attncheck.py). Only the highest score of each of the
300 detections per image is kept. The counts with score >= 0.5 are compared with results/D5_attncheck.jsonl and the
script stops if they differ. Writes results/R1_yolo_scores_1920.json.
"""

import argparse
import json
from pathlib import Path

import torch

import pipeline
from common import COCO_DIR, RESULTS_DIR, base_row, now, repo_commit
from d5_yolo import use_size
from selection import pick
from yolo_pipeline import OUTPUTS, require_yolo_env

CONFIGS = {"fp16": "fp16", "int8-ultralytics": "int8", "int8-ultralytics+score-fp16": "int8"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engines", type=Path, required=True)
    args = p.parse_args()
    require_yolo_env()
    use_size("1920")
    load, prepare, decode = pipeline.model_functions(pipeline.model_spec("yolo26m"), None)
    known = {}
    for line in open(RESULTS_DIR / "D5_attncheck.jsonl"):
        r = json.loads(line)
        if r.get("kind") == "detections" and r["size"] == "1088x1920":
            known[r["config"]] = (r["build1_against_reference"]["detections"], Path(r["engine_build1"]).name)
    names = pick("val2017", 100, 0)
    inputs = [prepare(load(COCO_DIR / "val2017" / n)) for n in names]
    out = {}
    with torch.inference_mode():
        for config in CONFIGS:
            expected, engine = known[config]
            backend = pipeline.TrtBackend(args.engines / engine, outputs=OUTPUTS)
            scores = []
            for x, meta in inputs:
                y = backend(x[None].cuda())[0].float().cpu()
                scores += decode((y,), meta[None])[2][0].tolist()
            n = sum(s >= 0.5 for s in scores)
            if n != expected:
                raise SystemExit(f"{config}: {n} detections with score >= 0.5, the attention check had {expected}")
            out[config] = {"engine": engine, "detections": len(scores), "score_ge_0_5": n, "max": max(scores),
                           "scores": sorted((round(s, 5) for s in scores), reverse=True)}
            print(config, len(scores), n, round(max(scores), 4))
            del backend
    row = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "images": len(names), "selection": 'pick("val2017", 100, 0)',
           "size": "1088x1920", "tensorrt": base_row().get("tensorrt"), "configs": out}
    (RESULTS_DIR / "R1_yolo_scores_1920.json").write_text(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
