# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""Tables of reports/D5_shared_eval_<date>.md. Prints Markdown.

  python scripts/d5_shared_report.py --d5a <path of results/D5a.jsonl> --d1-detections <folder of D1's detection files>

results/D5a.jsonl is on feature/d5a-yolo26-setup and D1's detection files are outside git, so both are arguments.
"""

import argparse
import json
from pathlib import Path

from common import RESULTS_DIR

K = ["map50_95", "map50", "ap_small", "ap_medium", "ap_large"]
D1 = {
    "fp16": "D1_dfine-m_fp16_tf32-on-autocast_trt-eval_20261216-085134",
    "fp32": "D1_dfine-m_fp32_tf32-off_trt-eval_20261216-084835",
}
YOLO_REF = "D5a_yolo26m_fp32_torch-nmsfree-square_coco-eval_20261217-091943"


def rows(path):
    return {r["run_id"]: r for r in map(json.loads, Path(path).read_text().splitlines())}


def num(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--d5a", required=True)
    p.add_argument("--d1-detections", required=True)
    args = p.parse_args()
    new, d1, d5a = rows(RESULTS_DIR / "D5_shared.jsonl"), rows(RESULTS_DIR / "D1.jsonl"), rows(args.d5a)
    data = Path(__file__).resolve().parent.parent / "data/detections"

    print("| Engine | mAP50-95 önce | mAP50-95 sonra | Beş metrik aynı | Tespit dosyası aynı | run_id önce | run_id sonra |")
    print("|---|---:|---:|---|---|---|---|")
    for precision, old in D1.items():
        run = next(k for k in new if k.startswith(f"D5_shared_dfine-m_{precision}_") and k.split("_")[-2] == "trt-eval")
        a, b = d1[old], new[run]
        same = (Path(args.d1_detections) / f"{old}.json").read_bytes() == (data / f"{run}.json").read_bytes()
        print(f"| {precision.upper()} | {num(a['map50_95'], 10)} | {num(b['map50_95'], 10)} | {'evet' if all(a[k] == b[k] for k in K) else 'hayır'} | "
              f"{'evet, byte byte' if same else 'hayır'} | `{old}` | `{run}` |")
    print()

    y = next(v for k, v in new.items() if k.startswith("D5_shared_yolo26m_fp32_torch-eval"))
    r = d5a[YOLO_REF]
    print("| YOLO26m PyTorch, NMS'siz, 640×640 | " + " | ".join(("mAP50-95", "mAP50", "AP small", "AP medium", "AP large")) + " | run_id |")
    print("|---|" + "---:|" * 5 + "---|")
    print(f"| Ultralytics val (D5a) | " + " | ".join(num(r[k]) for k in K) + f" | `{YOLO_REF}` |")
    print(f"| eval_coco.py + yolo_pipeline.py | " + " | ".join(num(y[k]) for k in K) + f" | `{y['run_id']}` |")
    print(f"| Fark (puan) | " + " | ".join(f"{100 * (y[k] - r[k]):+.4f}".replace(".", ",") for k in K) + " | |")
    print()

    ab = RESULTS_DIR / "D5_shared_ab.jsonl"
    if ab.exists():
        runs = list(map(json.loads, ab.read_text().splitlines()))
        for tag in sorted({r["experiment"].rsplit("-", 1)[0] for r in runs}):
            print(f"A/B oturumu {tag}: D1 FP16 engine'i, saat kilitli {runs[0]['lock_gr_mhz']} MHz, her koşu 3 tekrar x 1000 çıkarım. "
                  "Hücreler üç tekrarın medyanlarının ortası (en küçük-en büyük).")
            print()
            print("| Tur | Script | Model-only (ms) | End-to-end (ms) | Bellek (MB) | Saat dışı örnek | run_id |")
            print("|---:|---|---:|---:|---:|---:|---|")
            side = {"master": [], "shared": []}
            groups = {}
            for r in runs:
                if r["experiment"].startswith(tag + "-"):
                    groups.setdefault(r["run_id"].rsplit("_", 1)[0], []).append(r)
            for g, reps in groups.items():
                name = reps[0]["experiment"].rsplit("-", 1)[1]
                rnd = reps[0]["note"].split("round ")[1].split(",")[0]
                m = [x["lat_model_median_ms"] for x in reps]
                e = [x["lat_e2e_median_ms"] for x in reps]
                off = sum(int(x["note"].split("Clock samples off the locked value during the repeat: ")[1].split(" of")[0]) for x in reps)
                side[name] += [(sorted(m)[1], sorted(e)[1])]
                print(f"| {rnd} | {'master' if name == 'master' else 'feature/d5-shared-eval'} | {num(sorted(m)[1], 3)} ({num(min(m), 3)}-{num(max(m), 3)}) | "
                      f"{num(sorted(e)[1], 3)} ({num(min(e), 3)}-{num(max(e), 3)}) | {reps[0]['gpu_mem_mb']:.0f} | {off} | `{g}` |")
            mean = lambda v: sum(v) / len(v)
            for i, what in ((0, "Model-only"), (1, "End-to-end")):
                o, n = mean([x[i] for x in side["master"]]), mean([x[i] for x in side["shared"]])
                print(f"\n{what}: master {num(o, 3)} ms, feature/d5-shared-eval {num(n, 3)} ms, fark {100 * (n - o) / o:+.1f}".replace(".", ",") + " % (üç turun ortalaması)", end="")
            print("\n")

    for check in ("pre", "post"):
        f = RESULTS_DIR / f"yolo_check_prepost_{check}.json"
        if f.exists():
            c = json.loads(f.read_text())
            print(f"yolo_check_prepost {check}:", json.dumps({k: v for k, v in c.items() if not k.endswith("differences")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
