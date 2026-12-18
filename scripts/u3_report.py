"""Markdown tables of the U3 report, from results/ only.

  main     batch x configuration x precision: highest total FPS and the latency at that load (median, p95, p99), two
           cameras at 2x30 and 2x60 (aligned and half a period apart; batch 2 with the 2 ms rule and with pairing): latency
           median and p99, missed frames, launches with one frame; GPU utilization and power. One end-to-end round
  lines    "batch 1: X FPS, batch 2: Y FPS"
  model    latency.py: model-only, model-only with a CUDA Graph and end-to-end per batch, in ms per batch and per frame
  builds   the U3 builds: size, build time, precision summary
  diag     the diagnosis runs of u3_diag.py (b2-buf2 INT8 build 1, max mode, other warmup and frame counts)
  check    engine level (batch 2 against batch 1, batch 1 build 2 against build 1) and end-to-end (every configuration
           against b0 and b1-ref)
Per build the median of its three repeats, then the median over the builds, with the lowest and highest build in brackets.
"""

import argparse
import json
import re
from collections import defaultdict
from statistics import median

from common import RESULTS_DIR

CONFIGS = ("b1-ref", "b1-buf3", "b2-ref", "b2-buf2", "b2-buf3")
NAMES = {"b1-ref": "batch 1, tek akış", "b1-buf3": "batch 1, 3 slot", "b2-ref": "batch 2, tek akış", "b2-buf2": "batch 2, 2 slot",
         "b2-buf3": "batch 2, 3 slot"}
PREC = {"fp16": "FP16", "int8": "INT8 (D2 final)"}
CAMS = (("cam30-aligned", "cam30-aligned-w2"), ("cam30-offset", "cam30-offset-w2"), ("cam30-offset", "cam30-offset-pair"),
        ("cam60-aligned", "cam60-aligned-w2"), ("cam60-offset", "cam60-offset-w2"), ("cam60-offset", "cam60-offset-pair"))
CAM_NAMES = ["2×30 aynı anda", "2×30 yarım periyot kayık, 2 ms kuralı", "2×30 kayık, eşleme", "2×60 aynı anda",
             "2×60 kayık, 2 ms kuralı", "2×60 kayık, eşleme"]


def jsonl(name):
    path = RESULTS_DIR / name
    return [json.loads(x) for x in open(path)] if path.exists() else []


def f(v, n=2):
    return "–" if v is None else f"{v:.{n}f}".replace(".", ",")


def stats(per_build):
    x = [median(v) for _, v in sorted(per_build.items())]
    return (median(x), min(x), max(x)) if x else None


def span(s, n=2):
    return f"{f(s[0], n)} [{f(s[1], n)}–{f(s[2], n)}]" if s else "–"


def rounds(name, key, expected):
    seen = defaultdict(set)
    for r in jsonl(name):
        if r["status"] == "valid" and r.get("round"):
            seen[r["round"]].add(key(r))
    return sorted(k for k, v in seen.items() if len(v) == expected)


def e2e(round_id):
    expected = 3 * 2 * (2 * 5 + 3 * 7)
    round_id = round_id or (rounds("U3_e2e.jsonl", lambda r: (r["config"], r["precision"], r["build"], r["mode"]), expected) or [None])[-1]
    d = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    sums = defaultdict(lambda: defaultdict(int))
    for r in jsonl("U3_e2e.jsonl"):
        if r["status"] == "valid" and r["round"] == round_id:
            key = (r["config"], r["precision"], r["mode"])
            for k in ("fps", "lat_median_ms", "lat_p95_ms", "lat_p99_ms", "gpu_util_mean_pct", "power_mean_w"):
                d[key][k][r["build"]].append(r[k])
            for k in ("frames_missed", "launches_with_one_frame", "frames_offered"):
                sums[key][k] += r[k]
    return round_id, d, sums


def main_table(round_id):
    round_id, d, sums = e2e(round_id)
    print(f"Tur: {round_id}\n")
    print("| Batch, yapılandırma | Precision | En yüksek toplam FPS [build aralığı] | O yükte gecikme medyan / p95 / p99 (ms) | "
          "GPU % / W, o yükte | " + " | ".join(f"{c}: medyan / p99 (ms), kaçan, tek frame'le" for c in CAM_NAMES) + " | GPU % / W, 2×60 aynı anda |")
    print("|---|---|---:|---:|---:|" + "---:|" * len(CAM_NAMES) + "---:|")
    for p in ("fp16", "int8"):
        for c in CONFIGS:
            m = d.get((c, p, "max"))
            if not m:
                continue
            batch = 2 if c.startswith("b2") else 1
            lat = " / ".join(f(stats(m[k])[0]) for k in ("lat_median_ms", "lat_p95_ms", "lat_p99_ms"))
            cells = []
            for one, two in CAMS:
                mode = two if batch == 2 else one
                if batch == 1 and mode.endswith("pair"):
                    mode = one
                x = d.get((c, p, mode))
                s = sums[(c, p, mode)]
                cells.append(f"{f(stats(x['lat_median_ms'])[0])} / {f(stats(x['lat_p99_ms'])[0])}, {s['frames_missed']}, "
                             f"{s['launches_with_one_frame'] if batch == 2 else '–'}" if x else "–")
            a = d.get((c, p, "cam60-aligned-w2" if batch == 2 else "cam60-aligned"))
            tail = f" | {f(stats(a['gpu_util_mean_pct'])[0], 0)} / {f(stats(a['power_mean_w'])[0], 0)} |" if a else " | – |"
            print(f"| {NAMES[c]} | {PREC[p]} | {span(stats(m['fps']), 1)} | {lat} | "
                  f"{f(stats(m['gpu_util_mean_pct'])[0], 0)} / {f(stats(m['power_mean_w'])[0], 0)} | " + " | ".join(cells) + tail)
    rows = [r for r in jsonl("U3_e2e.jsonl") if r["round"] == round_id]
    print(f"\nTurun satırı: {len(rows)}. Kilitten sapan saat örneği olan satır: {sum(r['clock_samples_off_lock'] > 0 for r in rows)}. "
          "Kaçan ve tek frame'le başlatılan: üç build ve üç tekrarın toplamı. Batch 1'de iki kameranın frame'leri sırayla, tek tek "
          "işleniyor (bekleme kuralı yok), bu yüzden \"kayık, eşleme\" sütunu batch 1'de \"kayık\" ile aynı ölçüm.")


def lines(round_id):
    round_id, d, _ = e2e(round_id)
    for p in ("fp16", "int8"):
        for one, two in (("b1-ref", "b2-ref"), ("b1-buf3", "b2-buf3")):
            a, b = stats(d[(one, p, "max")]["fps"]), stats(d[(two, p, "max")]["fps"])
            la, lb = stats(d[(one, p, "max")]["lat_median_ms"]), stats(d[(two, p, "max")]["lat_median_ms"])
            print(f"- {PREC[p]}, {NAMES[one].split(', ')[1]}: **batch 1'le {f(a[0], 1)} FPS, batch 2'yle {f(b[0], 1)} FPS** "
                  f"(o yükte gecikme medyanı {f(la[0])} ms'den {f(lb[0])} ms'ye)")


NOTE = re.compile(r"(fp16|int8)-b(\d), build (\d)\. U3 latency round (\d{8}-\d{6})")


def model_table(round_id):
    rows = [r for r in jsonl("U3.jsonl") if "_trt-latency_" in r["run_id"] and r["status"] == "valid" and NOTE.search(r["note"] or "")]
    ids = sorted({NOTE.search(r["note"]).group(4) for r in rows})
    round_id = round_id or (ids[-1] if ids else None)
    d = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        m = NOTE.search(r["note"])
        if m.group(4) == round_id:
            key = (m.group(1), int(m.group(2)))
            for k in ("lat_model_median_ms", "lat_model_graph_median_ms", "lat_e2e_median_ms"):
                d[key][k][int(m.group(3))].append(r[k])
    print(f"Tur: {round_id}\n")
    print("| Precision | Batch | Model-only (ms/batch) [build aralığı] | Frame başına | Graph'lı model-only (ms/batch) [build aralığı] | "
          "Frame başına | latency.py end-to-end (ms/batch) | Graph'lı, frame başına, batch 1'e göre |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for p in ("fp16", "int8"):
        g1 = stats(d[(p, 1)]["lat_model_graph_median_ms"])
        for b in (1, 2):
            x = d.get((p, b))
            if not x:
                continue
            m, g, e = (stats(x[k]) for k in ("lat_model_median_ms", "lat_model_graph_median_ms", "lat_e2e_median_ms"))
            print(f"| {PREC[p]} | {b} | {span(m, 3)} | {f(m[0] / b, 3)} | {span(g, 3)} | {f(g[0] / b, 3)} | {f(e[0])} | "
                  f"{'' if b == 1 else '%' + f((g[0] / b / g1[0] - 1) * 100, 1)} |")


def builds_table(_):
    print("| Build run_id | Boyut (MiB) | Build süresi (s) | Katman hassasiyeti |\n|---|---:|---:|---|")
    for r in jsonl("U3.jsonl"):
        if "_trt-build_" in r["run_id"]:
            s = r["layer_precision_summary"]["layers"]
            print(f"| `{r['run_id']}` | {f(r['engine_size_mb'], 1)} | {f(r['build_time_s'], 1)} | {', '.join(f'{k} {v}' for k, v in s.items())} |")


def check_table(_):
    print("Engine düzeyi (b0'ın CPU ön işlemesi, 200 frame):\n")
    print("| Precision | Karşılaştırma | Referans tespiti | Yeniden bulunan | Fazladan | Bayt bayt aynı frame |\n|---|---|---:|---:|---:|---:|")
    for r in jsonl("U3_engine_check.jsonl"):
        for k, label in (("batch2_against_batch1", "batch 2, batch 1'e karşı"), ("batch1_build2_against_batch1", "batch 1 build 2, build 1'e karşı")):
            c = r[k]
            same = r["batch2_same_bytes_as_batch1_frames"] if k.startswith("batch2") else "–"
            print(f"| {PREC[r['precision']]} | {label} | {c['detections_b0']} | {c['found_again']} | {c['new_detections']} | {same} |")
    print("\nUçtan uca (her yapılandırma 200 frame, en yüksek yük):\n")
    print("| Precision | Yapılandırma | Dönen | Sırası doğru | B0 tespiti | B0'dan yeniden bulunan | Fazladan | b1-ref tespiti | "
          "b1-ref'ten yeniden bulunan | Fazladan | b1-ref ile bayt bayt aynı frame |")
    print("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in jsonl("U3_check.jsonl"):
        print(f"| {PREC[r['precision']]} | {r['config']} | {r['frames_returned']} | {'evet' if r['returned_in_frame_order'] else 'hayır'} | "
              f"{r['detections_b0_vs_b0']} | {r['found_again_vs_b0']} | {r['new_detections_vs_b0']} | {r['detections_b0_vs_b1_ref']} | "
              f"{r['found_again_vs_b1_ref']} | {r['new_detections_vs_b1_ref']} | {r['byte_identical_to_b1_ref']} |")


def diag_table(_):
    print("| Ayar | Tekrar 1 / 2 / 3: FPS | Gecikme medyanı (ms) |\n|---|---:|---:|")
    groups = defaultdict(list)
    for r in jsonl("U3_diag_e2e.jsonl"):
        groups[r["note"]].append(r)
    for note, rows in groups.items():
        rows.sort(key=lambda r: r["repeat"])
        print(f"| {note.removeprefix('U3 diag: ')} | {' / '.join(f(r['fps'], 1) for r in rows)} | "
              f"{' / '.join(f(r['lat_median_ms']) for r in rows)} |")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("table", choices=["main", "lines", "model", "builds", "check", "diag"])
    p.add_argument("--round")
    args = p.parse_args()
    {"main": main_table, "lines": lines, "model": model_table, "builds": builds_table, "check": check_table, "diag": diag_table}[args.table](args.round)


if __name__ == "__main__":
    main()
