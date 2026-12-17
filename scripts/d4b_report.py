"""Markdown tables of the D4b report, from results/ only.

  hi      1920x1088: FP16, D2 final and encoder-noattn. mAP of build 1 in TensorRT and ONNX Runtime (information only),
          latency.py model-only median with the range over the builds, change against FP16, block times (IProfiler,
          results/D4b_profile.jsonl, slow-mode rows set aside by d4_profile_check.py)
  graph   CUDA Graph: configuration x input size x (latency.py model-only, plain, graph, the graph's gain, INT8 against
          FP16 without and with the graph), and the byte check of the outputs
Latency comes from one D4b round (--round, default the newest). Per build the median of its three repeats, then the
median over the builds, with the fastest and slowest build in brackets.
"""

import argparse
import re
from collections import defaultdict
from statistics import median

from d2_kademeli import jsonl

HI = "1920x1088"
D2_FINAL = "encoder-decoder-noattn-nocoord-entropy-n500"
NAMES = {"fp16": "FP16 referansı", "d2final": "D2 final", "encnoattn": "encoder-noattn"}
NOTE = re.compile(r"(\w+)-(640|1920), build (\d)\. D4b round (\d{8}-\d{6}),")


def f(v, n=3):
    return "eksik" if v is None else f"{v:.{n}f}".replace(".", ",")


def stats(per_build):
    x = [median(v) for _, v in sorted(per_build.items())]
    return (median(x), min(x), max(x)) if x else None


def span(s):
    return f"{f(s[0])} [{f(s[1])}–{f(s[2])}]" if s else "ölçülmedi"


def pct(a, b):
    return f"%{f((a / b - 1) * 100, 1)}" if a and b else ""


def protocol_rows(round_id):
    """(config, size) -> build -> [model-only median of each latency.py repeat] for one round."""
    out, rounds = defaultdict(lambda: defaultdict(list)), set()
    for r in jsonl("D4b.jsonl"):
        m = NOTE.search(r.get("note") or "")
        if m and "_trt-latency_" in r["run_id"] and r["status"] == "valid":
            rounds.add(m.group(4))
            if round_id is None or m.group(4) == round_id:
                out[(m.group(1), int(m.group(2)))][int(m.group(3))].append(r["lat_model_median_ms"])
    return out, rounds


def graph_rows(round_id):
    out = defaultdict(lambda: defaultdict(list))
    for r in jsonl("D4b_graph.jsonl"):
        if r["status"] == "valid" and r["round"] == round_id:
            out[(r["config"], r["input"], r["mode"])][r["build"]].append(r["lat_model_median_ms"])
    return out


def accuracy(config):
    """TensorRT and ONNX Runtime mAP at 1920x1088, build 1."""
    if config == "fp16":
        t = [r for r in jsonl("D2b.jsonl") if f"_fp16_tf32-on-{HI}-autocast-b1_trt-eval_" in r["run_id"] and r["status"] == "valid"]
        return (t[-1]["map50_95"] if t else None), None
    tag, src = (f"{HI}-{D2_FINAL}", ("D2b.jsonl", "D2b_ort.jsonl")) if config == "d2final" else \
        (f"{HI}-encoder-noattn-entropy-n500", ("D4b.jsonl", "D4b_ort.jsonl"))
    t = [r for r in jsonl(src[0]) if f"_int8_tf32-on-{tag}-b1_trt-eval_" in r["run_id"] and r["status"] == "valid"]
    o = [r for r in jsonl(src[1]) if r["onnx"].endswith(f"_{tag}.onnx") and r.get("status") != "invalid"]
    return (t[-1]["map50_95"] if t else None), (o[-1]["map50_95"] if o else None)


def blocks(config):
    pat = {"fp16": rf"_fp16_tf32-on-{HI}-autocast-b1_", "d2final": rf"tf32-on-{HI}-{D2_FINAL}-b1_",
           "encnoattn": rf"tf32-on-{HI}-encoder-noattn-entropy-n500-b1_"}[config]
    rows = [r for r in jsonl("D4b_profile.jsonl") if r["status"] == "valid" and re.search(pat, r["engine"])]
    if not rows:
        return None, 0
    return [median(r["block_ms"].get(b, 0) for r in rows) for b in ("backbone", "encoder", "decoder")] + \
        [median(r["total_ms"] for r in rows)], len(rows)


def hi_table(round_id):
    lat, rounds = protocol_rows(None)
    round_id = round_id or max(rounds)
    lat, _ = protocol_rows(round_id)
    ref = stats(lat[("fp16", 1920)])
    print(f"Tur: {round_id}\n")
    print("| Yapılandırma | mAP50-95 1920 TensorRT (bilgi) | mAP50-95 1920 ONNX Runtime (bilgi) | Model-only (ms) [build aralığı] | "
          "FP16'ya göre | Backbone (ms) | Encoder (ms) | Decoder (ms) | Profil toplamı (ms) | Profil satırı |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in ("fp16", "d2final", "encnoattn"):
        t, o = accuracy(c)
        s = stats(lat[(c, 1920)])
        b, n = blocks(c)
        print(f"| {NAMES[c]} | {f(t, 4)} | {f(o, 4) if o is not None else ''} | {span(s)} | {pct(s[0], ref[0]) if c != 'fp16' else ''} | "
              + (" | ".join(f(v) for v in b) if b else "ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi") + f" | {n} |")


def graph_table(round_id):
    _, rounds = protocol_rows(None)
    round_id = round_id or max(rounds)
    lat, _ = protocol_rows(round_id)
    g = graph_rows(round_id)
    print(f"Tur: {round_id}\n")
    print("| Yapılandırma | Girdi | latency.py model-only (ms) | Graph'sız (ms) [build aralığı] | Graph'lı (ms) [build aralığı] | "
          "Graph'ın kazancı | FP16'ya göre, graph'sız | FP16'ya göre, graph'lı |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for size in (640, 1920):
        ref_p, ref_g = stats(g[("fp16", size, "plain")]), stats(g[("fp16", size, "graph")])
        for c in ("fp16", "d2final", "encnoattn"):
            p, q, l = stats(g[(c, size, "plain")]), stats(g[(c, size, "graph")]), stats(lat[(c, size)])
            print(f"| {NAMES[c]} | {size} | {f(l[0]) if l else 'ölçülmedi'} | {span(p)} | {span(q)} | {pct(q[0], p[0]) if p and q else ''} | "
                  f"{pct(p[0], ref_p[0]) if c != 'fp16' and p and ref_p else ''} | {pct(q[0], ref_g[0]) if c != 'fp16' and q and ref_g else ''} |")
    print("\n| Engine | Girdi | Aynı çıktı veren girdi | En büyük fark pred_logits | En büyük fark pred_boxes |\n|---|---:|---:|---:|---:|")
    for r in jsonl("D4b_graph_check.jsonl"):
        if r["status"] == "valid":
            print(f"| `{r['engine'].split('/')[-1].removesuffix('.engine')}` | {1920 if HI in r['engine'] else 640} | "
                  f"{r['byte_identical_inputs']}/{r['inputs']} | {r['max_abs_diff']['pred_logits']:g} | {r['max_abs_diff']['pred_boxes']:g} |")
    off = [r["clock_samples_off_lock"] for r in jsonl("D4b_graph.jsonl") if r["status"] == "valid" and r["round"] == round_id]
    print(f"\nGraph ölçümü tekrarları: {len(off)}, kilitten sapan saat örneği olan tekrar: {sum(x > 0 for x in off)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("table", choices=["hi", "graph"])
    p.add_argument("--round")
    args = p.parse_args()
    (hi_table if args.table == "hi" else graph_table)(args.round)


if __name__ == "__main__":
    main()
