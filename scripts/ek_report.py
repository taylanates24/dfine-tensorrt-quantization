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
    """name -> {"plain"|"graph"|"e2e": build -> [repeat medians]}; name is the member name of the round, batch divides to time per frame."""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in jsonl("EK.jsonl"):
        m = NOTE.search(r.get("note") or "")
        if m and m.group(5) == round_id and "_trt-latency_" in r["run_id"] and r["status"] == "valid":
            name = r["note"].split(", build")[0]
            out[name]["plain"][int(m.group(4))].append(r["lat_model_median_ms"] / batch)
            out[name]["e2e"][int(m.group(4))].append(r["lat_e2e_median_ms"] / batch)
    for r in jsonl("EK_graph.jsonl"):
        if r["status"] == "valid" and r["round"] == round_id:
            out[r["config"]][r["mode"]][r["build"]].append(r["lat_model_median_ms"] / batch)
    return out


def rounds():
    ids = defaultdict(set)
    for r in jsonl("EK.jsonl"):
        m = NOTE.search(r.get("note") or "")
        if m and "_trt-latency_" in r["run_id"]:
            ids[(r["note"].split(", build")[0].rsplit("-bs", 1)[-1] if "-bs" in r["note"].split(", build")[0] else "step1")].add(m.group(5))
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
    p0, g0, p1, g1 = (stats(ref["plain"]), stats(ref["graph"]), stats(int8["plain"]), stats(int8["graph"]))
    for n in ("fp16-1920", "int8-d2final-1920", "fp8-fp16-1920", "diag-pan-decoder-1920"):
        d = lat[n]
        p, g = stats(d["plain"]), stats(d["graph"])
        m = mp[n]
        loss = f"{(mp['fp16-1920']['map50_95'] - m['map50_95']) * 100:.2f}".replace(".", ",") if m and n != "fp16-1920" else "–"
        share = lambda a, b0, b1: f"%{f((b0[0] - a[0]) / (b0[0] - b1[0]) * 100, 1)}" if a and n not in ("fp16-1920", "int8-d2final-1920") else ""
        print(f"| {n.removesuffix('-1920')} | {f(m and m['map50_95'], 4)} | {loss} | {span(p)} | {span(g)} | {'' if n == 'fp16-1920' else pct(p, p0)} | "
              f"{'' if n == 'fp16-1920' else pct(g, g0)} | {'' if n == 'int8-d2final-1920' else pct(g, g1)} | {share(p, p0, p1)} | {share(g, g0, g1)} | "
              f"`{m['run_id'] if m else '–'}` |")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("table", choices=["step1"])
    p.add_argument("--round", default="")
    args = p.parse_args()
    if args.table == "step1":
        step1(args.round or max(r for r in (rr for s in rounds().values() for rr in s)))


if __name__ == "__main__":
    main()
