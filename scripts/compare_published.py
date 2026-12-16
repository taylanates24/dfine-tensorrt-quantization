"""Print our D-FINE-M FP32 mAP50-95 next to the published log value, in mAP points (0-100)."""

import ast
import json

from common import RESULTS_DIR

LIMIT = 0.2  # points, from the D0 task

excerpt = (RESULTS_DIR / "published/dfine_m_coco_eval_excerpt.txt").read_text().splitlines()
published = 100 * ast.literal_eval(excerpt[-1].split(": ", 1)[1])["coco_eval_bbox"]
print("| run_id | mAP50-95 | published log | difference | within 0.2 |\n|---|---:|---:|---:|---|")
for line in open(RESULTS_DIR / "D0.jsonl"):
    r = json.loads(line)
    if r["status"] == "valid" and r["map50_95"] is not None:
        diff = 100 * r["map50_95"] - published
        ok = "yes" if abs(diff) <= LIMIT else "no"
        print(f"| {r['run_id']} | {100 * r['map50_95']:.3f} | {published:.3f} | {diff:+.3f} | {ok} |")
