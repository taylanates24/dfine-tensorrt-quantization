"""Tables and the loss figure of the F1920b report, from results/ only.

  resume   the resume test (results/F1920b_resume_check.json and F1920b_resume_test.jsonl)
  chunks   every chunk of the long run: stage, start and end, iterations, mean losses (total and components), iteration
           time, data loader share, peak GPU memory, frozen parts unchanged, and the 500-image subset mAP of its EMA weights
  full     full val2017 mAP at 1920x1088: before (F1920a), F1920a variant A (2000 iterations) and this phase's results,
           with AP small, medium and large
  driver   the driver's log (decisions, failures)
  figure   results/F1920b_losses.png: total loss and the components per iteration (moving mean of 200), both stages
"""

import argparse
import csv
import json
from statistics import mean

from common import RESULTS_DIR

COMPONENTS = ("loss_vfl", "loss_bbox", "loss_giou", "loss_fgl", "loss_ddf")


def jsonl(name):
    path = RESULTS_DIR / name
    return [json.loads(x) for x in open(path)] if path.exists() else []


def f(v, n=3):
    return "–" if v is None else f"{v:.{n}f}".replace(".", ",")


def iters(name):
    path = RESULTS_DIR / f"F1920b_iters_{name}.csv"
    if not path.exists():
        return []
    with open(path) as fh:
        rows = []
        for r in csv.DictReader(fh):
            x = {k: (float(v) if k not in ("stage", "image_ids") else v) for k, v in r.items()}
            for c in COMPONENTS:
                x[c] = sum(v for k, v in x.items() if isinstance(v, float) and (k == c or k.startswith(c + "_")))
            rows.append(x)
        # an iteration that a failed chunk had already written is in the file again from the resumed chunk: the last one counts
        return sorted({r["global_iter"]: r for r in rows}.values(), key=lambda r: r["global_iter"])


def resume(_):
    c = json.loads((RESULTS_DIR / "F1920b_resume_check.json").read_text())
    print("| Karşılaştırma (rt_full1'e karşı) | İterasyon | Görüntü kimlikleri aynı | Kayıp farkı, ort. 0–99 | Kayıp farkı, ort. 100–199 | "
          "En büyük kayıp farkı | Son model ağırlıkları, en büyük fark | Son EMA ağırlıkları, en büyük fark |")
    print("|---|---:|---|---:|---:|---:|---:|---:|")
    for k, label in (("rt_full2", "ikinci kesintisiz koşu"), ("rt_split", "100 + 100, arada yeni süreç")):
        r = c[k]
        print(f"| {label} | {r['iterations']} | {'evet' if r['image_ids_identical'] else 'HAYIR'} | {r['loss_abs_diff_mean_0_99']:g} | "
              f"{r['loss_abs_diff_mean_100_199']:g} | {r['loss_abs_diff_max']:g} | {r['final_model_max_abs_diff']:g} | {r['final_ema_max_abs_diff']:g} |")
    print(f"\nSınır: {c['bound']}. Sonuç: {'geçti' if c['passed'] else 'GEÇMEDİ'}.")
    print("\n| Koşu | run_id | İterasyon | Kayıp ortalaması | Devam edildi mi |\n|---|---|---:|---:|---|")
    for r in jsonl("F1920b_resume_test.jsonl"):
        print(f"| {r['name']} | `{r['run_id']}` | {r['global_iter_start']}–{r['global_iter_end']} | {f(r['loss_mean'])} | "
              f"{'evet, ' + r['resumed_from'] if r['resumed_from'] else 'hayır'} |")


def chunks(_):
    sub = {r["label"]: r for r in jsonl("F1920b_subset.jsonl") if r["status"] == "valid"}
    data = {s: iters(s) for s in ("step1", "step2")}
    print("| Aşama | Başlangıç | Bitiş | Global iterasyon | Epoch içi | Toplam kayıp ort. | " + " | ".join(c.removeprefix("loss_") for c in COMPONENTS) +
          " | İterasyon medyanı (ms) | Dataloader payı | En yüksek ayrılan (GiB) | Donuk kısımlar değişmedi | Alt küme mAP50-95 (EMA) | run_id |")
    print("|---|---|---|---:|---:|---:|" + "---:|" * len(COMPONENTS) + "---:|---:|---:|---|---:|---|")
    for r in jsonl("F1920b_chunks.jsonl"):
        if r["kind"] != "train":
            continue
        rows = [x for x in data.get(r["name"], []) if r["global_iter_start"] <= x["global_iter"] < r["global_iter_end"]]
        comps = " | ".join(f(mean(x[c] for x in rows)) if rows else "–" for c in COMPONENTS)
        s = sub.get(f"{r['stage']}-{r['global_iter_end']}")
        print(f"| {r['stage']} | {r['start'][11:16]} | {r['end'][11:16]} | {r['global_iter_start']}–{r['global_iter_end']} | "
              f"{r['epoch_iter_start']}–{r['epoch_iter_end']} / {r['iters_per_epoch']} | {f(r['loss_mean'])} | {comps} | {f(r['iter_median_ms'], 0)} | "
              f"%{f(100 * r['data_wait_share'], 1) if r['data_wait_share'] is not None else '–'} | {f(r['peak_reserved_gib'], 2)} | "
              f"{'evet' if r['frozen_unchanged'] else 'HAYIR'} | {f(s['map50_95'], 4) if s else ('bellek hatası' if r['out_of_memory'] else '–')} | `{r['run_id']}` |")
    b = [r for r in jsonl("F1920a_subset.jsonl") if r["label"] in ("before", "A-ema")]
    print("\nAynı alt kümede: " + ", ".join(f"{'önce' if r['label'] == 'before' else 'F1920a varyant A (2000 iterasyon)'} {f(r['map50_95'], 4)}" for r in b) + ".")


def full(_):
    print("| Model | Görüntü | mAP50-95 | mAP50 | AP small | AP medium | AP large | run_id |\n|---|---:|---:|---:|---:|---:|---:|---|")
    for r in jsonl("F1920a.jsonl"):
        if "_torch-eval_" in r["run_id"] and r["status"] == "valid" and "variant B" not in r["note"]:
            name = "F1920a varyant A, 2000 iterasyon" if "variant A" in r["note"] else "önce (640'ta eğitilmiş)"
            print(f"| {name} | 5000 | {f(r['map50_95'], 4)} | {f(r['map50'], 4)} | {f(r['ap_small'], 4)} | {f(r['ap_medium'], 4)} | "
                  f"{f(r['ap_large'], 4)} | `{r['run_id']}` |")
    for r in jsonl("F1920b.jsonl"):
        if r["status"] == "valid":
            name = ("F1920b adım 2, ilk parça (5000 iterasyon)" if "first chunk" in r["note"] else "F1920b adım 2 sonu" if "step 2" in r["note"]
                    else "F1920b adım 1 sonu (bir epoch)")
            print(f"| {name} | 5000 | {f(r['map50_95'], 4)} | {f(r['map50'], 4)} | {f(r['ap_small'], 4)} | {f(r['ap_medium'], 4)} | "
                  f"{f(r['ap_large'], 4)} | `{r['run_id']}` |")
    best = RESULTS_DIR / "F1920b_best.json"
    if best.exists():
        b = json.loads(best.read_text())
        print(f"\nEn iyi: `{b['best']}` (mAP50-95 {f(b['map50_95'], 4)}), bağ `{b['link']}`.")
    print("\nHepsi PyTorch FP32, deploy grafı, EMA ağırlıkları (önce: COCO ağırlıkları), 1920×1088 düz resize, ortak eval_coco.py.")


def driver(_):
    print("| Zaman | Olay | Ayrıntı |\n|---|---|---|")
    for r in jsonl("F1920b_driver.jsonl"):
        rest = {k: v for k, v in r.items() if k not in ("date", "event")}
        print(f"| {r['date'][11:19]} | {r['event']} | {', '.join(f'{k}: {v}' for k, v in rest.items())} |")


def figure(_):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, c in zip(axes.flat, ("loss", *COMPONENTS)):
        for s in ("step1", "step2"):
            rows = iters(s)
            if not rows:
                continue
            x = np.array([r["global_iter"] for r in rows])
            y = np.array([r[c] for r in rows])
            k = 200
            if len(y) > k:
                ax.plot(x[k - 1:], np.convolve(y, np.ones(k) / k, mode="valid"), label=s)
        ax.set_title(c)
        ax.set_xlabel("iteration")
        ax.legend()
    fig.suptitle("F1920b: D-FINE-M at 1920x1088, long fine-tune, losses (moving mean of 200)")
    fig.tight_layout()
    out = RESULTS_DIR / "F1920b_losses.png"
    fig.savefig(out, dpi=110)
    print(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("table", choices=["resume", "chunks", "full", "driver", "figure"])
    args = p.parse_args()
    {"resume": resume, "chunks": chunks, "full": full, "driver": driver, "figure": figure}[args.table](args)


if __name__ == "__main__":
    main()
