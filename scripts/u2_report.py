"""Markdown tables of the U2 report, from results/ only.

  main    configuration x precision: highest FPS (frames always available) and the latency at that load (median, p95, p99),
          latency at 30, 60 and 120 FPS input (median and p99) with missed frames, GPU utilization and power. One round
          (--round, default the newest complete one). Per build the median of its three repeats, then the median over the
          builds, with the lowest and highest build in brackets
  lines   "single stream X FPS, with pipelining Y FPS"
  limit   the FPS the GPU time of one frame allows (U1's stage breakdown of the fused graph, results/U1.jsonl)
  check   outputs of every configuration against b0 and U1 step 7 (results/U2_check.jsonl)
"""

import argparse
import json
from collections import defaultdict
from statistics import median

from common import RESULTS_DIR

CONFIGS = ("ref", "buf2", "buf3", "thr2", "thr3")
NAMES = {"ref": "0: tek akış (U1 adım 7)", "buf2": "1: 2 slot, tek thread", "buf3": "1: 3 slot, tek thread",
         "thr2": "2: 2 slot, 3 thread", "thr3": "2: 3 slot, 3 thread"}
PREC = {"fp16": "FP16", "int8": "INT8 (D2 final)"}
MODES = ("max", "rate30", "rate60", "rate120")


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


def rounds():
    seen = defaultdict(set)
    for r in jsonl("U2.jsonl"):
        if r["status"] == "valid" and r["round"]:
            seen[r["round"]].add((r["config"], r["precision"], r["build"], r["mode"]))
    return sorted(k for k, v in seen.items() if len(v) == len(CONFIGS) * 2 * 3 * len(MODES))


def collect(round_id):
    d = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    missed = defaultdict(int)
    for r in jsonl("U2.jsonl"):
        if r["status"] == "valid" and r["round"] == round_id:
            key = (r["config"], r["precision"], r["mode"])
            for k in ("fps", "lat_median_ms", "lat_p95_ms", "lat_p99_ms", "gpu_util_mean_pct", "power_mean_w"):
                d[key][k][r["build"]].append(r[k])
            missed[key] += r["frames_missed"]
    return d, missed


def main_table(round_id):
    round_id = round_id or (rounds() or [None])[-1]
    d, missed = collect(round_id)
    print(f"Tur: {round_id}\n")
    print("| Yapılandırma | Precision | En yüksek FPS [build aralığı] | Gecikme o yükte: medyan / p95 / p99 (ms) | GPU kullanımı (%) / güç (W), o yükte | "
          "30 FPS girişte: medyan / p99 (ms), kaçan | 60 FPS: medyan / p99, kaçan | 120 FPS: medyan / p99, kaçan | GPU % / W, 60 FPS'te |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for p in ("fp16", "int8"):
        for c in CONFIGS:
            m = d.get((c, p, "max"))
            if not m:
                continue
            fps = stats(m["fps"])
            lat = "/".join(f(stats(m[k])[0]) for k in ("lat_median_ms", "lat_p95_ms", "lat_p99_ms"))
            util = f"{f(stats(m['gpu_util_mean_pct'])[0], 0)} / {f(stats(m['power_mean_w'])[0], 0)}"
            rates = []
            for mode in ("rate30", "rate60", "rate120"):
                x = d.get((c, p, mode))
                rates.append(f"{f(stats(x['lat_median_ms'])[0])} / {f(stats(x['lat_p99_ms'])[0])}, {missed[(c, p, mode)]}" if x else "–")
            x = d.get((c, p, "rate60"))
            u60 = f"{f(stats(x['gpu_util_mean_pct'])[0], 0)} / {f(stats(x['power_mean_w'])[0], 0)}" if x else "–"
            print(f"| {NAMES[c]} | {PREC[p]} | {span(fps, 1)} | {lat.replace('/', ' / ')} | {util} | {' | '.join(rates)} | {u60} |")
    rows = [r for r in jsonl("U2.jsonl") if r["round"] == round_id]
    print(f"\nTurun satırı: {len(rows)}. Kilitten sapan saat örneği olan satır: {sum(r['clock_samples_off_lock'] > 0 for r in rows)}. "
          "Kaçan: üç build ve üç tekrarın toplamı (her hızda 9 × 10 s).")


def lines(round_id):
    round_id = round_id or (rounds() or [None])[-1]
    d, _ = collect(round_id)
    for p in ("fp16", "int8"):
        ref = stats(d[("ref", p, "max")]["fps"])
        best = max((c for c in CONFIGS if c != "ref"), key=lambda c: stats(d[(c, p, "max")]["fps"])[0])
        b = stats(d[(best, p, "max")]["fps"])
        lm = stats(d[(best, p, "max")]["lat_median_ms"])
        lr = stats(d[("ref", p, "max")]["lat_median_ms"])
        print(f"- {PREC[p]}: **tek akış {f(ref[0], 1)} FPS, pipelining'le {f(b[0], 1)} FPS** ({NAMES[best]}; "
              f"gecikme medyanı {f(lr[0])} ms'den {f(lm[0])} ms'ye)")


def gpu_limit(precision):
    """U1: GPU time of one replay of the fused graph (stage breakdown, CUDA events), median over its builds, and 1000 / it."""
    rows = [r for r in jsonl("U1.jsonl") if r["status"] == "valid" and r["kind"] == "stages" and r["step"] == "fused"
            and r["precision"] == precision]
    if not rows:
        return None, None
    ms = median(r["stages_gpu_ms"]["graph"]["median"] for r in rows)
    return ms, 1000 / ms


def limit_lines(_):
    for p in ("fp16", "int8"):
        ms, fps = gpu_limit(p)
        print(f"- {PREC[p]}: U1'de bir frame'in graph'ı GPU'da {f(ms, 3)} ms (CUDA event, 3 build'in medyanı), yani GPU yalnızca bu işi "
              f"art arda yapsa en çok {f(fps, 1)} FPS")


def check_table(_):
    print("| Precision | Yapılandırma | Kare | Dönen | U1 adım 7 ile bayt bayt aynı | B0 tespiti | Yeniden bulunan | Fazladan |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in jsonl("U2_check.jsonl"):
        print(f"| {PREC[r['precision']]} | {r['config']} | {r['frames']} | {r['frames_returned']} | {r['byte_identical_to_u1_step7']} | "
              f"{r['detections_b0_vs_b0']} | {r['found_again_vs_b0']} | {r['new_detections_vs_b0']} |")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("table", choices=["main", "lines", "limit", "check"])
    p.add_argument("--round")
    args = p.parse_args()
    {"main": main_table, "lines": lines, "limit": limit_lines, "check": check_table}[args.table](args.round)


if __name__ == "__main__":
    main()
