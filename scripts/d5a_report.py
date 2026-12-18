# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""Tables of reports/D5a_<date>.md from results/D5a.jsonl and results/D5a_model.json. Prints Markdown.

  python scripts/d5a_report.py
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PUBLISHED = {"nms": 53.1, "nmsfree": 52.5}  # as in scripts/d5a_eval.py
LIMIT = 0.2
HEAD = {"nms": "one-to-many, NMS", "nmsfree": "one-to-one, NMS'siz"}
INPUT = {"rect": "rect=True (yayımlanan ayar)", "square": "rect=False, 640×640"}
SCORER = {"ultralytics-val": "faster-coco-eval (Ultralytics)", "coco-eval": "pycocotools"}


def num(x, digits=4):
    return f"{x:.{digits}f}".replace(".", ",")


def main():
    rows = [json.loads(line) for line in (ROOT / "results/D5a.jsonl").read_text().splitlines()]
    print("| Head | Girdi | Puanlayan | mAP50-95 | mAP50 | AP small | AP medium | AP large | Yayımlanan | Fark (puan) | run_id |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in rows:
        head, geometry, scorer = re.match(r".*_torch-(nms|nmsfree)-(rect|square)_(ultralytics-val|coco-eval)_", r["run_id"]).groups()
        diff = 100 * r["map50_95"] - PUBLISHED[head]
        print(f"| {HEAD[head]} | {INPUT[geometry]} | {SCORER[scorer]} | {num(r['map50_95'])} | {num(r['map50'])} | {num(r['ap_small'])} | "
              f"{num(r['ap_medium'])} | {num(r['ap_large'])} | {num(PUBLISHED[head], 1)} | {diff:+.3f}".replace(".", ",")
              + f" | `{r['run_id']}` |")
    print()
    same = {}
    for r in rows:
        same.setdefault(r["run_id"].rsplit("_", 2)[0], []).append(r["map50_95"])
    print("İki puanlayıcının farkı (mAP50-95):", ", ".join(f"{k.split('torch-')[1]}: {abs(v[0] - v[1]):.2e}" for k, v in same.items()))
    rect = [r for r in rows if "-rect_" in r["run_id"]]
    print("rect=True koşularında yayımlanan değerden en büyük sapma:",
          f"{max(abs(100 * r['map50_95'] - PUBLISHED[r['run_id'].split('torch-')[1].split('-')[0]]) for r in rect):.3f} puan, sınır {LIMIT}")
    m = json.loads((ROOT / "results/D5a_model.json").read_text())
    print(f"Model: {m['head']}, parametre {m['parameters_unfused']} (fuse sonrası {m['nms']['parameters_fused']}), "
          f"ham çıktı NMS'li {m['nms']['raw_output_shape']}, NMS'siz {m['nmsfree']['raw_output_shape']}, head max_det {m['max_det']}, "
          f"sınıf eşlemesi COCO_IDS ile aynı: {m['class_ids_equal_pipeline_COCO_IDS']}")


if __name__ == "__main__":
    main()
