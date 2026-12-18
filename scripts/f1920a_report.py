"""Tables and the loss figure of the F1920a report, from results/ only.

  before    full val2017 mAP of the 640-trained weights at 1920x1088 in PyTorch (results/F1920a.jsonl), next to D2b's
            TensorRT FP32 value at the same size (results/D2b.jsonl)
  memory    the batch probe (results/F1920a_mem.jsonl): batch, fits, peak GPU memory, iteration time, data loader share
  limit     GPU memory one process can allocate (results/F1920a_gpu_limit.jsonl, scripts/f1920a_memcap.py)
  timing    speed runs (results/F1920a_train.jsonl, kind timing): workers, iteration time, data loader share, images/s and
            the time of one epoch of train2017 (iterations per epoch x median iteration time)
  variants  variants A and B: iterations, losses at the start and the end (mean of 50 iterations), time, memory, frozen
            parts unchanged, and the 500-image subset mAP (EMA weights) next to the weights before fine-tuning
  losses    mean losses per block of 50 iterations, A and B side by side (components summed over their terms)
  figure    results/F1920a_losses.png: total loss and each component per iteration (moving mean of 25), A and B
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


def before(_):
    rows = [r for r in jsonl("F1920a.jsonl") if "_torch-eval_" in r["run_id"] and r["status"] == "valid"]
    d2b = [r for r in jsonl("D2b.jsonl") if "_fp32_tf32-off-1920x1088-b1_trt-eval_" in r["run_id"] and r["status"] == "valid"]
    print("| Model | Çalışma | Görüntü | mAP50-95 | mAP50 | AP small | AP medium | AP large | run_id |\n|---|---|---:|---:|---:|---:|---:|---:|---|")
    for r in rows:
        name = ("varyant A, 2000 iterasyon, EMA" if "variant A" in r["note"] else "varyant B, 2000 iterasyon, EMA" if "variant B" in r["note"]
                else "640'ta eğitilmiş D-FINE-M (önce)")
        print(f"| {name}, 1920×1088 | PyTorch FP32 | 5000 | {f(r['map50_95'], 4)} | {f(r['map50'], 4)} | {f(r['ap_small'], 4)} | "
              f"{f(r['ap_medium'], 4)} | {f(r['ap_large'], 4)} | `{r['run_id']}` |")
    for r in d2b[-1:]:
        print(f"| aynı model (D2b, bilgi) | TensorRT FP32 | 5000 | {f(r['map50_95'], 4)} | {f(r['map50'], 4)} | {f(r['ap_small'], 4)} | "
              f"{f(r['ap_medium'], 4)} | {f(r['ap_large'], 4)} | `{r['run_id']}` |")


def memory(_):
    print("| Varyant | Batch | Workers | Sığıyor | Hata | En yüksek ayrılan (GiB) | En yüksek kullanılan (GiB) | Cihazın en az boş belleği (GiB) | "
          "İterasyon medyanı (ms) | Dataloader payı | run_id |")
    print("|---|---:|---:|---|---|---:|---:|---:|---:|---:|---|")
    for r in jsonl("F1920a_mem.jsonl"):
        print(f"| {r['variant']} | {r['batch']} | {r['workers']} | {'evet' if r['fits'] else 'hayır'} | {'OOM' if r['out_of_memory'] else ''} | "
              f"{f(r['peak_reserved_gib'], 2)} | {f(r['peak_allocated_gib'], 2)} | {f(r['device_free_min_gib'], 2)} | {f(r['iter_median_ms'], 0)} | "
              f"%{f(100 * r['data_wait_share'], 1) if r['data_wait_share'] is not None else '–'} | `{r['run_id']}` |")


def limit(_):
    print("| Parça (MiB) | expandable_segments | Başta boş (GiB) | Ayrılabilen (GiB) | Durduğunda boş (GiB) | Kartın toplamı (GiB) |\n|---:|---|---:|---:|---:|---:|")
    for r in jsonl("F1920a_gpu_limit.jsonl"):
        print(f"| {r['chunk_mib']} | {'açık' if r['expandable_segments'] else 'kapalı'} | {f(r['free_at_start_gib'], 2)} | {f(r['allocated_gib'], 2)} | "
              f"{f(r['free_at_stop_gib'], 2)} | {f(r['total_gib'], 2)} |")


def timing(_):
    print("| Varyant | Batch | Workers | Zamanlanan iterasyon | İterasyon medyanı (ms) | Dataloader bekleme medyanı (ms) | Dataloader payı | "
          "Görüntü/s | Epoch başına iterasyon | Bir epoch (saat) | En yüksek ayrılan (GiB) | run_id |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in jsonl("F1920a_train.jsonl"):
        if r["kind"] in ("timing", "train") and r["status"] == "valid" and r["iter_median_ms"]:
            hours = r["iters_per_epoch"] * r["iter_mean_ms"] / 1000 / 3600
            print(f"| {r['variant']} | {r['batch']} | {r['workers']} | {r['timed_iters']} | {f(r['iter_median_ms'], 0)} | "
                  f"{f(r['data_wait_median_ms'], 1)} | %{f(100 * r['data_wait_share'], 1)} | {f(r['images_per_s'], 2)} | {r['iters_per_epoch']} | "
                  f"{f(hours, 2)} | {f(r['peak_reserved_gib'], 2)} | `{r['run_id']}` |")
    print("\nBir epoch = epoch başına iterasyon × ortalama iterasyon süresi (ilk iterasyonlar hariç); değerlendirme ve checkpoint süresi dahil değil.")


def losses_of(run_id):
    """Per iteration: the total loss and each component summed over all its terms (main, aux, pre, enc and denoising
    outputs; upstream's criterion returns them separately, already weighted)."""
    with open(RESULTS_DIR / f"F1920a_loss_{run_id}.csv") as fh:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]
    for r in rows:
        for c in COMPONENTS:
            r[c] = sum(v for k, v in r.items() if k == c or k.startswith(c + "_"))
    return rows


def runs():
    return {r["variant"]: r for r in jsonl("F1920a_train.jsonl") if r["kind"] == "train" and r["status"] == "valid" and r.get("checkpoint")}


def subset_rows():
    return {r["label"]: r for r in jsonl("F1920a_subset.jsonl") if r["status"] == "valid"}


def variants(_):
    rs, sub = runs(), subset_rows()
    b = sub.get("before")
    print("| Varyant | Açık kısım | Eğitilen parametre | İterasyon | Toplam kayıp, ilk 50 | Toplam kayıp, son 50 | İterasyon medyanı (ms) | "
          "Dataloader payı | En yüksek ayrılan (GiB) | Donuk kısımlar değişmedi | 500 görüntü mAP50-95 (EMA) | Önceye göre (puan) | run_id |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|")
    if b:
        print(f"| önce | – | – | – | – | – | – | – | – | – | {f(b['map50_95'], 4)} | | `{b['run_id']}` |")
    for v, label in (("A", "decoder"), ("B", "encoder ve decoder")):
        r = rs.get(v)
        if not r:
            continue
        ls = losses_of(r["run_id"])
        s = sub.get(f"{v}-ema")
        print(f"| {v} | {label} | {r['trainable_parameters']} | {r['iters_done']} | {f(mean(x['loss'] for x in ls[:50]))} | "
              f"{f(mean(x['loss'] for x in ls[-50:]))} | {f(r['iter_median_ms'], 0)} | %{f(100 * r['data_wait_share'], 1)} | "
              f"{f(r['peak_reserved_gib'], 2)} | {'evet' if r['frozen_unchanged'] else 'HAYIR'} ({', '.join(r['frozen_digest_after'])}) | "
              f"{f(s['map50_95'], 4) if s else '–'} | {f(100 * (s['map50_95'] - b['map50_95']), 2) if s and b else '–'} | `{r['run_id']}` |")


def losses(_):
    rs = runs()
    data = {v: losses_of(r["run_id"]) for v, r in rs.items()}
    n = min(len(x) for x in data.values()) if data else 0
    print("| İterasyonlar | " + " | ".join(f"{v}: {c.removeprefix('loss_')}" for c in ("loss", *COMPONENTS) for v in sorted(data)) + " |")
    print("|---|" + "---:|" * (len(data) * (1 + len(COMPONENTS))) + "")
    for a in range(0, n, 50):
        cells = [f(mean(x[c] for x in data[v][a:a + 50])) for c in ("loss", *COMPONENTS) for v in sorted(data)]
        print(f"| {a}–{min(a + 50, n) - 1} | " + " | ".join(cells) + " |")


def figure(_):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rs = runs()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, c in zip(axes.flat, ("loss", *COMPONENTS)):
        for v, r in sorted(rs.items()):
            y = np.array([x[c] for x in losses_of(r["run_id"])])
            k = 25
            smooth = np.convolve(y, np.ones(k) / k, mode="valid")
            ax.plot(np.arange(len(y)), y, alpha=0.2)
            ax.plot(np.arange(k - 1, len(y)), smooth, label=f"{v} ({'decoder' if v == 'A' else 'encoder + decoder'})")
        ax.set_title(c)
        ax.set_xlabel("iteration")
        ax.legend()
    fig.suptitle("F1920a: D-FINE-M at 1920x1088, short fine-tune, losses (moving mean of 25)")
    fig.tight_layout()
    out = RESULTS_DIR / "F1920a_losses.png"
    fig.savefig(out, dpi=110)
    print(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("table", choices=["before", "memory", "limit", "timing", "variants", "losses", "figure"])
    args = p.parse_args()
    {"before": before, "memory": memory, "limit": limit, "timing": timing, "variants": variants, "losses": losses, "figure": figure}[args.table](args)


if __name__ == "__main__":
    main()
