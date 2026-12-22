"""Markdown tables of the extra measurements (EK) from results/ only.

  step1    speed of the diagnosis variant of F1920c at 1920x1088 against FP16, INT8 D2 final and fp8-fp16 (round of ek_run.py)
  step2    FP16, INT8 D2 final and fp8-fp16 at batch 4 and 8 (rounds of ek_batch.py), time per frame

Per build the median of its repeats, then the median over the builds with the fastest and slowest build in brackets.
"""

import argparse
import json
import re
from collections import defaultdict
from statistics import median

from common import RESULTS_DIR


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


def pct(a, b):
    return f"%{f((a[0] / b[0] - 1) * 100, 1)}" if a and b else "–"


NOTE = re.compile(r"([a-z0-9-]+?)(?:-(640|1920))?(?:-bs(\d))?, build (\d)\. EK (?:batch )?round (\d{8}-\d{6})")


def latency(round_id, batch=1):
    """name -> {"model" (latency.py rows) | "plain" and "graph" (graph measurement rows) | "e2e": build -> [repeat medians]}; name is the member name of the round, batch divides to time per frame."""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in jsonl("EK.jsonl"):
        m = NOTE.search(r.get("note") or "")
        if m and m.group(5) == round_id and "_trt-latency_" in r["run_id"] and r["status"] == "valid":
            name = r["note"].split(", build")[0]
            out[name]["model"][int(m.group(4))].append(r["lat_model_median_ms"] / batch)
            out[name]["e2e"][int(m.group(4))].append(r["lat_e2e_median_ms"] / batch)
    for r in jsonl("EK_graph.jsonl"):
        if r["status"] == "valid" and r["round"] == round_id:
            out[r["config"]][r["mode"]][r["build"]].append(r["lat_model_median_ms"] / batch)
    return out


def plain(d):
    """Model-only without a graph: latency.py's rows when the round has them, else the plain mode of the graph measurement (1920 batch rounds)."""
    return stats(d["model"]) or stats(d["plain"])


def rounds():
    ids = defaultdict(set)
    for r in jsonl("EK.jsonl"):
        m = NOTE.search(r.get("note") or "")
        if m and "_trt-latency_" in r["run_id"]:
            ids[(r["note"].split(", build")[0].rsplit("-bs", 1)[-1] if "-bs" in r["note"].split(", build")[0] else "step1")].add(m.group(5))
    for r in jsonl("EK_graph.jsonl"):
        if r["status"] == "valid" and "-bs" in r["config"]:
            ids[r["config"].rsplit("-bs", 1)[-1]].add(r["round"])
    return ids


def step1(round_id):
    lat = latency(round_id)
    maps = {"fp16-1920": ("F1920c.jsonl", "fp16_tf32-on-1920x1088-f1920-autocast-b1_trt-eval"),
            "int8-d2final-1920": ("F1920c.jsonl", "int8_tf32-on-f1920-1920x1088-encoder-decoder-noattn-nocoord-entropy-n500-b1_trt-eval"),
            "fp8-fp16-1920": ("FP8.jsonl", "fp8_tf32-on-f1920-1920x1088-fp8-fp16-b1_trt-eval"),
            "diag-pan-decoder-1920": ("F1920c_diag.jsonl", "diag-pan-decoder-b1_trt-eval")}
    mp = {}
    for k, (file, pat) in maps.items():
        hits = [r for r in jsonl(file) if pat in r["run_id"] and r["status"] == "valid" and r.get("map50_95") is not None]
        mp[k] = hits[-1] if hits else None
    ref, int8 = lat["fp16-1920"], lat["int8-d2final-1920"]
    print(f"Tur: {round_id}\n")
    print("| Yapılandırma | mAP50-95 1920 | FP16'ya göre kayıp (puan) | Model-only (ms) [build aralığı] | Graph'lı model-only (ms) [build aralığı] | "
          "Model-only, FP16'ya göre | Graph'lı, FP16'ya göre | Graph'lı, INT8 D2 final'a göre | Model-only: INT8'in kazancının korunan payı | Graph'lı: korunan pay | mAP run_id |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    p0, g0, p1, g1 = (plain(ref), stats(ref["graph"]), plain(int8), stats(int8["graph"]))
    for n in ("fp16-1920", "int8-d2final-1920", "fp8-fp16-1920", "diag-pan-decoder-1920"):
        d = lat[n]
        p, g = plain(d), stats(d["graph"])
        m = mp[n]
        loss = f"{(mp['fp16-1920']['map50_95'] - m['map50_95']) * 100:.2f}".replace(".", ",") if m and n != "fp16-1920" else "–"
        share = lambda a, b0, b1: f"%{f((b0[0] - a[0]) / (b0[0] - b1[0]) * 100, 1)}" if a and n not in ("fp16-1920", "int8-d2final-1920") else ""
        print(f"| {n.removesuffix('-1920')} | {f(m and m['map50_95'], 4)} | {loss} | {span(p)} | {span(g)} | {'' if n == 'fp16-1920' else pct(p, p0)} | "
              f"{'' if n == 'fp16-1920' else pct(g, g0)} | {'' if n == 'int8-d2final-1920' else pct(g, g1)} | {share(p, p0, p1)} | {share(g, g0, g1)} | "
              f"`{m['run_id'] if m else '–'}` |")


def find_round(size, batch):
    """Newest valid round with all three members of a size and batch (3 builds each)."""
    seen = defaultdict(lambda: defaultdict(set))
    for r in jsonl("EK.jsonl"):
        m = re.search(rf"(fp16|int8|fp8)-{size}-bs{batch}, build (\d)\. EK batch round (\d{{8}}-\d{{6}})", r.get("note") or "")
        if m and "_trt-latency_" in r["run_id"] and r["status"] == "valid":
            seen[m.group(3)][m.group(1)].add(int(m.group(2)))
    for r in jsonl("EK_graph.jsonl"):
        m = re.fullmatch(rf"(fp16|int8|fp8)-{size}-bs{batch}", r["config"])
        if m and r["status"] == "valid":
            seen[r["round"]][m.group(1)].add(r["build"])
    ok = [k for k, v in seen.items() if len(v) == 3 and all(len(b) == 3 for b in v.values())]
    return max(ok) if ok else None


def step2(size, batch):
    rid = find_round(size, batch)
    if not rid:
        print(f"{size}x batch {batch}: tamamlanmış tur yok (ölçülemedi)\n")
        return None
    lat = latency(rid, batch)
    names = [(c, f"{c}-{size}-bs{batch}") for c in ("fp16", "int8", "fp8")]
    label = {"fp16": "FP16 (AutoCast)", "int8": "INT8 D2 final", "fp8": "fp8-fp16"}
    st = {c: (plain(lat[n]), stats(lat[n]["graph"])) for c, n in names}
    print(f"Girdi {size}{'' if size == 640 else 'x1088'}, batch {batch}, tur {rid}. Süreler kare başına (batch süresi / {batch}).\n")
    print("| Yapılandırma | Kare başına model-only (ms) [build aralığı] | Kare başına graph'lı (ms) [build aralığı] | Batch süresi, graph'lı (ms) | Model-only, FP16'ya göre | "
          "Graph'lı, FP16'ya göre | Model-only, INT8'e göre | Graph'lı, INT8'e göre |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    for c, n in names:
        p, g = st[c]
        print(f"| {label[c]} | {span(p)} | {span(g)} | {f(g[0] * batch if g else None)} | {'' if c == 'fp16' else pct(p, st['fp16'][0])} | {'' if c == 'fp16' else pct(g, st['fp16'][1])} | "
              f"{'' if c == 'int8' else pct(p, st['int8'][0])} | {'' if c == 'int8' else pct(g, st['int8'][1])} |")
    print()
    return rid, st


def trend():
    """fp8-fp16 against FP16 and INT8 for every size and batch: batch 1 comes from the FP8 phase's rounds (reports/FP8_2026-12-20.md)."""
    print("| Girdi | Batch | fp8-fp16 / FP16, model-only | fp8-fp16 / FP16, graph'lı | fp8-fp16 / INT8, model-only | fp8-fp16 / INT8, graph'lı | Kare başına FP16, graph'lı (ms) | Kare başına fp8-fp16, graph'lı (ms) | Kare başına INT8, graph'lı (ms) |\n"
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for size in (640, 1920):
        for batch in (4, 8):
            rid = find_round(size, batch)
            if not rid:
                print(f"| {size} | {batch} | ölçülemedi | | | | | | |")
                continue
            lat = latency(rid, batch)
            s = {c: (plain(lat[f"{c}-{size}-bs{batch}"]), stats(lat[f"{c}-{size}-bs{batch}"]["graph"])) for c in ("fp16", "int8", "fp8")}
            print(f"| {size} | {batch} | {pct(s['fp8'][0], s['fp16'][0])} | {pct(s['fp8'][1], s['fp16'][1])} | {pct(s['fp8'][0], s['int8'][0])} | {pct(s['fp8'][1], s['int8'][1])} | "
                  f"{f(s['fp16'][1][0])} | {f(s['fp8'][1][0])} | {f(s['int8'][1][0])} |")


def batchcheck():
    print("| Girdi | Batch | Yapılandırma | Batch 1 engine'inin tespiti (skor ≥ 0,5) | Batch N'de bulunan | Batch N'de yeni | Batch 1'in 2. build'inde bulunan | Orada yeni |\n|---|---:|---|---:|---:|---:|---:|---:|")
    for r in jsonl("EK_batch_check.jsonl"):
        if r["status"] != "valid":
            continue
        a, b = r["batchN_against_batch1"], r["batch1_build2_against_batch1"]
        print(f"| {r['size']} | {r['batch']} | {r['config']} | {a['detections_reference']} | {a['found_again']} | {a['new_detections']} | {b['found_again']} | {b['new_detections']} |")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("table", choices=["step1", "step2", "trend", "batchcheck"])
    p.add_argument("--round", default="")
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--batch", type=int, default=4)
    args = p.parse_args()
    if args.table == "step2":
        step2(args.size, args.batch)
    elif args.table == "trend":
        trend()
    elif args.table == "batchcheck":
        batchcheck()
    elif args.table == "step1":
        step1(args.round or max(rounds()["step1"]))


if __name__ == "__main__":
    main()
