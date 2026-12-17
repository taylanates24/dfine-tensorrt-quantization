"""Markdown tables of the U1 report, from results/ only.

  main    step x precision: latency median and p95, single-stream FPS, the stage breakdown (wall and GPU), GPU busy and
          waiting time per frame, change against b0. One round (--round, default the newest complete one). Per build the
          median of its three repeats, then the median over the builds, with the fastest and slowest build in brackets
  fps     the "from XX FPS to YY FPS" lines
  check   every step against b0 on the 200 frames (results/U1_check.jsonl), all rows, invalid ones marked
"""

import argparse
import json
from collections import defaultdict
from statistics import median

from common import RESULTS_DIR

STEPS = ("b0", "b0cv", "pinned", "gpupre", "gpupost", "graph")
EXTRA = ("fused",)  # measured in its own round by u1_fused.py
NAMES = {"b0": "B0: CPU yolu (pipeline.py, PIL)", "b0cv": "B0, OpenCV ile (bilgi)", "pinned": "3: pinned bellek, asenkron kopya",
         "gpupre": "4: ön işleme GPU'da", "gpupost": "5: son işleme de GPU'da", "graph": "6: tek CUDA Graph", "fused": "7: 6 + tek fused ön işleme kernel'i"}
PREC = {"fp16": "FP16", "int8": "INT8 (D2 final)"}


def jsonl(name):
    path = RESULTS_DIR / name
    return [json.loads(x) for x in open(path)] if path.exists() else []


def f(v, n=3):
    return "–" if v is None else f"{v:.{n}f}".replace(".", ",")


def stats(per_build):
    x = [median(v) for _, v in sorted(per_build.items())]
    return (median(x), min(x), max(x)) if x else None


def span(s, n=3):
    return f"{f(s[0], n)} [{f(s[1], n)}–{f(s[2], n)}]" if s else "ölçülmedi"


def rounds():
    """Rounds with every step and precision measured on 3 builds."""
    seen = defaultdict(set)
    for r in jsonl("U1.jsonl"):
        if r["status"] == "valid" and r["kind"] == "latency" and r["round"]:
            seen[r["round"]].add((r["step"], r["precision"], r["build"]))
    return sorted(k for k, v in seen.items() if len(v) == len(STEPS) * 2 * 3)


def extra_round(step):
    seen = defaultdict(set)
    for r in jsonl("U1.jsonl"):
        if r["status"] == "valid" and r["kind"] == "latency" and r["step"] == step and r["round"]:
            seen[r["round"]].add((r["precision"], r["build"]))
    done = sorted(k for k, v in seen.items() if len(v) == 6)
    return done[-1] if done else None


def collect(round_id):
    lat = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    stages = defaultdict(list)
    wanted = {round_id} | {extra_round(e) for e in EXTRA}
    for r in jsonl("U1.jsonl"):
        if r["status"] != "valid" or r["round"] not in wanted or (r["round"] != round_id and r["step"] not in EXTRA):
            continue
        key = (r["step"], r["precision"])
        if r["kind"] == "latency":
            for k in ("lat_median_ms", "lat_p95_ms", "fps"):
                lat[key][k][r["build"]].append(r[k])
        else:
            stages[key].append(r)
    return lat, stages


def stage_text(rows, field):
    names = list(rows[0][field])
    return " · ".join(f"{n} {f(median(r[field][n]['median'] for r in rows))}" for n in names)


def gpu_busy(rows):
    """Median over the builds of the summed GPU stage medians of a build."""
    return median(sum(v["median"] for v in r["stages_gpu_ms"].values()) for r in rows) if rows else None


def main_table(round_id):
    done = rounds()
    round_id = round_id or (done[-1] if done else None)
    lat, stages = collect(round_id)
    print(f"Tur: {round_id}\n")
    print("| Adım | Precision | Gecikme medyanı (ms) [build aralığı] | p95 (ms) | FPS (tek akış) | B0'a göre gecikme | Hızlanma | "
          "Aşamalar, duvar saati (ms, ayrı ölçüm) | GPU aşamaları (ms, CUDA event) | GPU'nun çalıştığı (ms/frame) | GPU'nun beklediği (ms/frame) |")
    print("|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|")
    for p in ("fp16", "int8"):
        ref = stats(lat[("b0", p)]["lat_median_ms"])
        for s in (*STEPS, *EXTRA):
            d = lat.get((s, p))
            if not d:
                continue
            m, p95, fps = (stats(d[k]) for k in ("lat_median_ms", "lat_p95_ms", "fps"))
            st = stages.get((s, p), [])
            busy = gpu_busy(st)
            print(f"| {NAMES[s]} | {PREC[p]} | {span(m)} | {f(p95[0])} | {f(fps[0], 1)} | "
                  f"{'' if s == 'b0' else '%' + f((m[0] / ref[0] - 1) * 100, 1)} | {'' if s == 'b0' else f(ref[0] / m[0], 2) + '×'} | "
                  f"{stage_text(st, 'stages_wall_ms') if st else '–'} | {stage_text(st, 'stages_gpu_ms') if st else '–'} | "
                  f"{f(busy)} | {f(m[0] - busy) if busy is not None else '–'} |")
    extra = {e: extra_round(e) for e in EXTRA}
    rows = [r for r in jsonl("U1.jsonl") if r["round"] == round_id or (r["step"] in EXTRA and r["round"] == extra[r["step"]])]
    off = sum(r["clock_samples_off_lock"] > 0 for r in rows)
    print(f"\nAdım 7'nin turu: {extra}. Turların satırı: {len(rows)} ({sum(r['kind'] == 'latency' for r in rows)} gecikme tekrarı, "
          f"{sum(r['kind'] == 'stages' for r in rows)} aşama ölçümü). Kilitten sapan saat örneği olan satır: {off}.")
    print("\nGPU'nun beklediği = gecikme medyanı − GPU aşamalarının toplamı. GPU aşamaları ayrı ölçümden, aşamalar arasında "
          "senkronizasyonla. Gecikme ve FPS ayrı ölçümden, senkronizasyonsuz.")


def fps_lines(round_id):
    done = rounds()
    round_id = round_id or (done[-1] if done else None)
    lat, _ = collect(round_id)
    for p in ("fp16", "int8"):
        for last in ("graph", *EXTRA):
            if not lat.get((last, p)):
                continue
            num = NAMES[last].split(":")[0]
            suffix = {"6": "'ya", "7": "'ye"}[num]
            a, b = stats(lat[("b0", p)]["fps"]), stats(lat[(last, p)]["fps"])
            ma, mb = stats(lat[("b0", p)]["lat_median_ms"]), stats(lat[(last, p)]["lat_median_ms"])
            print(f"- {PREC[p]}, 1920×1080 frame, batch 1, B0'dan adım {num}{suffix}: **{f(a[0], 1)} FPS'ten {f(b[0], 1)} FPS'e** "
                  f"(gecikme medyanı {f(ma[0], 2)} ms'den {f(mb[0], 2)} ms'ye)")


def check_table(_):
    print("| Precision | Adım | GPU resize | Kare | B0 tespiti (skor ≥ 0,5) | Yeniden bulunan | Fazladan | Girdisi B0 ile bayt bayt aynı kare (20'de) | "
          "Farklı değer payı | En büyük fark (×255) | Durum |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in jsonl("U1_check.jsonl"):
        print(f"| {PREC[r['precision']]} | {r['step']} | {r.get('gpu_resize') or ('pil, fused kernel' if r['step'] == 'fused' else '–')} | {r['frames']} | {r['detections_b0']} | "
              f"{r['found_again']} | {r['new_detections']} | {r.get('input_bit_identical_frames', '–')} | "
              f"%{f(100 * r['input_share_values_different'], 2)} | {f(r['input_max_abs_diff_x255'], 2)} | "
              f"{r['status']}{' (' + r['date'][11:16] + ')'} |")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("table", choices=["main", "fps", "check"])
    p.add_argument("--round")
    args = p.parse_args()
    {"main": main_table, "fps": fps_lines, "check": check_table}[args.table](args.round)


if __name__ == "__main__":
    main()
