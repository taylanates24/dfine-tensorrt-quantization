"""Markdown tables of the D2yan report, from results/ only.

  main     configuration x TensorRT version x input size: mAP50-95 of build 1 (640), ONNX Runtime mAP of the same Q/DQ model
           and the difference, latency.py model-only and end-to-end median, model-only with a CUDA Graph, each with the
           range over the builds, and the change against FP16 of the same version and against FP16 of TensorRT 11.5
  builds   every D2yan build row: precision summary, size, build time, clock
  compare  TensorRT against ONNX Runtime on 100 val images (compare_outputs.py), D2yan and the D2 final reference
  mha      fused attention layers of the builds (results/D2yan_mha.json)
  pairs    direct comparisons of two round members (attention variant against D2 final, 10.16 against 11.5)
  graphcheck  plain and graph outputs of build 1 of the TensorRT 10 engines (results/D2yan_graph_check.jsonl)
Latency comes from one D2yan round (--round, default the newest). Per build the median of its three repeats, then the
median over the builds, with the fastest and slowest build in brackets.
"""

import argparse
import json
import re
from collections import defaultdict
from statistics import median

from common import RESULTS_DIR
from d2_kademeli import FP16_EVAL, jsonl

HI = "1920x1088"
D2_FINAL = "encoder-decoder-noattn-nocoord-entropy-n500"
ATTN = "encoder-decoder-nocoord-entropy-n500"
NOTE = re.compile(r"(trt1[01])-([a-z0-9]+)-(640|1920), build (\d)\. D2yan round (\d{8}-\d{6}),")
CONFIGS = [("fp16", "FP16 (AutoCast)"), ("d2final", "Explicit INT8, D2 final"), ("attn", "Explicit INT8, attention dahil"),
           ("implicit", "Implicit INT8 (entropy calibrator)")]
VERSION = {"trt11": "11.5.0.63", "trt10": "10.16.1.11"}


def f(v, n=3):
    return "–" if v is None else f"{v:.{n}f}".replace(".", ",")


def stats(per_build):
    x = [median(v) for _, v in sorted(per_build.items())]
    return (median(x), min(x), max(x)) if x else None


def span1(s):
    return f"{f(s[0], 0)} [{f(s[1], 0)}–{f(s[2], 0)}]" if s else "–"


def span(s):
    return f"{f(s[0])} [{f(s[1])}–{f(s[2])}]" if s else "ölçülmedi"


def pct(a, b):
    return f"%{f((a[0] / b[0] - 1) * 100, 1)}" if a and b else "–"


def latest_round():
    rounds = {m.group(5) for r in jsonl("D2yan.jsonl") if (m := NOTE.search(r.get("note") or ""))}
    return max(rounds) if rounds else None


def latency(round_id):
    """(version, config, size) -> {"model"|"e2e"|"plain"|"graph": build -> [repeat medians]}."""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in jsonl("D2yan.jsonl"):
        m = NOTE.search(r.get("note") or "")
        if m and m.group(5) == round_id and "_trt-latency_" in r["run_id"] and r["status"] == "valid":
            key = (m.group(1), m.group(2), int(m.group(3)))
            out[key]["model"][int(m.group(4))].append(r["lat_model_median_ms"])
            out[key]["e2e"][int(m.group(4))].append(r["lat_e2e_median_ms"])
            if r["run_id"].endswith("_r1"):  # docs/protocol.md: GPU memory is repeat 1 of each build
                out[key]["mem"][int(m.group(4))].append(r["gpu_mem_mb"])
            b = re.search(r"engine (\S+_trt-build_\d{8}-\d{6})\.", r["note"])
            out[key]["build_ids"][int(m.group(4))] = b.group(1) if b else None
    for r in jsonl("D2yan_graph.jsonl"):
        if r["status"] == "valid" and r["round"] == round_id:
            v, c, s = r["config"].split("-")
            out[(v, c, int(s))][r["mode"]][r["build"]].append(r["lat_model_median_ms"])
    return out


def sizes(build_ids):
    """Engine size in MiB of each build, from its build row."""
    wanted = set(build_ids.values())
    found = {r["run_id"]: r["engine_size_mb"] for src in ("D1.jsonl", "D1b.jsonl", "D2_kademeli.jsonl", "D2b.jsonl", "D2yan.jsonl")
             for r in jsonl(src) if r["run_id"] in wanted}
    x = [found[i] for i in wanted if i in found]
    return f"{f(median(x), 1)} [{f(min(x), 1)}–{f(max(x), 1)}]" if x else "–"


def last(rows):
    return rows[-1] if rows else None


def accuracy(version, config):
    """(TensorRT mAP of build 1, run_id, ONNX Runtime mAP) at 640."""
    if version == "trt11":
        if config == "fp16":
            r = last([r for r in jsonl("D1.jsonl") if r["run_id"] == FP16_EVAL])
            return (r["map50_95"], r["run_id"], None) if r else (None, None, None)
        tag, src = {"d2final": (D2_FINAL, "D2_kademeli.jsonl"), "attn": (ATTN, "D2yan.jsonl")}.get(config, (None, None))
    else:
        tag, src = "trt10-" + {"fp16": "autocast", "d2final": D2_FINAL, "attn": ATTN, "implicit": "implicit-entropy2-n500"}[config], "D2yan.jsonl"
    if tag is None:
        return None, None, None
    t = last([r for r in jsonl(src) if f"_tf32-on-{tag}-b1_trt-eval_" in r["run_id"] and r["status"] == "valid"])
    ort_src = {"d2final": "D2_kademeli_ort.jsonl", "attn": "D2yan_ort.jsonl"}.get(config)
    o = last([r for r in jsonl(ort_src) if r["onnx"].endswith(f"_{config == 'd2final' and D2_FINAL or ATTN}.onnx")
              and r.get("status") != "invalid"]) if ort_src else None
    return (t["map50_95"] if t else None), (t["run_id"] if t else None), (o["map50_95"] if o else None)


def main_table(round_id):
    round_id = round_id or latest_round()
    lat = latency(round_id)
    print(f"Tur: {round_id}\n")
    print("| Yapılandırma | TensorRT | Girdi | mAP50-95 TensorRT (b1) | mAP50-95 ONNX Runtime | Fark (puan) | Model-only (ms) [build aralığı] | "
          "Graph'lı model-only (ms) [build aralığı] | End-to-end (ms) [build aralığı] | Model-only, aynı sürümün FP16'sına göre | "
          "Graph'lı, aynı sürümün FP16'sına göre | Model-only, 11.5 FP16'ya göre | Engine (MiB) [build aralığı] | GPU belleği (MiB) [build aralığı] |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for size in (640, 1920):
        for config, name in CONFIGS:
            for v in ("trt11", "trt10"):
                d = lat.get((v, config, size))
                acc = accuracy(v, config) if size == 640 else (None, None, None)
                if d is None and acc[0] is None:
                    continue
                m, g, e = (stats(d[k]) if d else None for k in ("model", "graph", "e2e"))
                ref = lat.get((v, "fp16", size))
                ref11 = lat.get(("trt11", "fp16", size))
                rm, rg = (stats(ref["model"]), stats(ref["graph"])) if ref else (None, None)
                diff = f(100 * (acc[0] - acc[2]), 2) if acc[0] is not None and acc[2] is not None else "–"
                same = config == "fp16"
                print(f"| {name} | {VERSION[v]} | {size} | {f(acc[0], 4)} | {f(acc[2], 4)} | {diff} | {span(m)} | {span(g)} | {span(e)} | "
                      f"{'' if same else pct(m, rm)} | {'' if same else pct(g, rg)} | "
                      f"{'' if v == 'trt11' and same else pct(m, stats(ref11['model']) if ref11 else None)} | "
                      f"{sizes(d['build_ids']) if d else '–'} | {span1(stats(d['mem'])) if d else '–'} |")
    off = [r["clock_samples_off_lock"] for r in jsonl("D2yan_graph.jsonl") if r["status"] == "valid" and r["round"] == round_id]
    lat_rows = [r for r in jsonl("D2yan.jsonl") if (m := NOTE.search(r.get("note") or "")) and m.group(5) == round_id
                and "_trt-latency_" in r["run_id"]]
    offl = [int(x.group(1)) for r in lat_rows if (x := re.search(r"off the locked value during the repeat: (\d+) of", r["note"]))]
    print(f"\nlatency.py tekrarı: {len(lat_rows)}, kilitten sapan saat örneği olan: {sum(x > 0 for x in offl)}. "
          f"Graph ölçümü tekrarı: {len(off)}, kilitten sapan saat örneği olan: {sum(x > 0 for x in off)}.")
    print("\nmAP satırlarının run_id'leri:")
    for config, _ in CONFIGS:
        for v in ("trt11", "trt10"):
            a = accuracy(v, config)
            if a[1]:
                print(f"- {VERSION[v]} {config}: `{a[1]}`")


def builds_table(_):
    """Every D2yan build. The precision summary of the TensorRT 10 builds comes from results/D2yan_layer_precision.json
    (recomputed from the layer dumps), the build rows have 'unknown' there."""
    fixed = {b["build_run_id"]: b["summary"]["layers"] for b in json.loads((RESULTS_DIR / "D2yan_layer_precision.json").read_text())}
    print("| Build run_id | TensorRT | Saat | Boyut (MiB) | Build süresi (s) | Katman hassasiyeti |\n|---|---|---|---:|---:|---|")
    for r in jsonl("D2yan.jsonl"):
        if "_trt-build_" in r["run_id"]:
            s = fixed.get(r["run_id"], r["layer_precision_summary"]["layers"])
            print(f"| `{r['run_id']}` | {r['tensorrt']} | {r['clock_mode']} | {f(r['engine_size_mb'], 1)} | {f(r['build_time_s'], 1)} | "
                  f"{', '.join(f'{k} {v}' for k, v in s.items())} |" + ("" if r["status"] == "valid" else f" invalid: {r['note']}"))


def compare_table(_):
    """matched: queries paired one to one; matched_confident: only those with score >= 0.3 in ONNX Runtime. At 1920x1088 the
    640-trained model has almost no such queries (mAP about 0.14), so the matched columns are the ones to read there."""
    files = sorted((RESULTS_DIR / "D2yan_compare").glob("*.json")) + sorted((RESULTS_DIR / "D4_compare").glob("*.json"))
    print("| Dosya | TensorRT | Eşleştirilmiş: logit | box | Güvenli sorgu sayısı | Eşleştirilmiş, güvenli: logit | box | NaN/inf görüntü |\n"
          "|---|---|---:|---:|---:|---:|---:|---:|")
    for p in files:
        d = json.loads(p.read_text())
        m, mc = d["max_abs_diff"]["matched"], d["max_abs_diff"]["matched_confident"]
        print(f"| `{p.name}` | {d.get('tensorrt')} | {f(m['pred_logits'])} | {f(m['pred_boxes'])} | {d['confident_queries']} | "
              f"{f(mc['pred_logits']) if d['confident_queries'] else '–'} | {f(mc['pred_boxes']) if d['confident_queries'] else '–'} | "
              f"{d['images_with_non_finite']} |")


def mha_table(_):
    """Fused attention layers per build group: builds, layers per build, input types, distinct kernels over the builds."""
    groups = defaultdict(list)
    for b in json.loads((RESULTS_DIR / "D2yan_mha.json").read_text()):
        groups[(b["tensorrt"], re.sub(r"(-b\d)?_trt-build_\d{8}-\d{6}$", "", re.sub(r"^D2yan_|^D2_kademeli_|^D2b_|^D1b?_", "", b["build_run_id"])).replace("-wsl2", ""))].append(b)
    print("| TensorRT | Build grubu | Build | mha katmanı / build | Girdi tipleri | Farklı kernel (3 build) |\n|---|---|---:|---:|---|---:|")
    for (v, g), bs in sorted(groups.items()):
        n = sorted({len(b["mha_layers"]) for b in bs})
        types = sorted({"/".join(h["inputs"]) for b in bs for h in b["mha_layers"]})
        kernels = {h["kernel"] for b in bs for h in b["mha_layers"]}
        print(f"| {v} | `{g}` | {len(bs)} | {'/'.join(map(str, n))} | {'; '.join(types)} | {len(kernels)} |")
    print("\nBuild 1 kernel adları, attention dahil yapılandırma:")
    for b in json.loads((RESULTS_DIR / "D2yan_mha.json").read_text()):
        if ATTN in b["build_run_id"] and "-b1_" in b["build_run_id"] and HI not in b["build_run_id"]:
            print(f"- {b['tensorrt']} `{b['build_run_id']}`: " + ", ".join(f"`{h['kernel']}`" for h in b["mha_layers"]))


def pairs_table(round_id):
    """Direct comparisons of two members of the round: change of the first against the second, per measure."""
    round_id = round_id or latest_round()
    lat = latency(round_id)
    pairs = [(("trt10", "attn"), ("trt10", "d2final")), (("trt10", "d2final"), ("trt11", "d2final")),
             (("trt10", "attn"), ("trt11", "d2final")), (("trt10", "fp16"), ("trt11", "fp16"))]
    label = {"trt11": "11.5", "trt10": "10.16", "fp16": "FP16", "d2final": "D2 final", "attn": "attention dahil"}
    print("| Karşılaştırma | Girdi | Model-only | Graph'lı model-only | End-to-end |\n|---|---:|---:|---:|---:|")
    for a, b in pairs:
        for size in (640, 1920):
            x, y = lat.get((*a, size)), lat.get((*b, size))
            if x and y:
                print(f"| {label[a[1]]} {label[a[0]]}, {label[b[1]]} {label[b[0]]}'{'ya' if b[0] == 'trt10' else 'e'} göre | {size} | "
                      + " | ".join(pct(stats(x[k]), stats(y[k])) for k in ("model", "graph", "e2e")) + " |")


def graphcheck_table(_):
    print("| Engine | Aynı çıktı veren girdi | En büyük fark pred_logits | En büyük fark pred_boxes |\n|---|---:|---:|---:|")
    for r in jsonl("D2yan_graph_check.jsonl"):
        if r["status"] == "valid":
            print(f"| `{r['engine'].split('/')[-1].removesuffix('.engine')}` | {r['byte_identical_inputs']}/{r['inputs']} | "
                  f"{r['max_abs_diff']['pred_logits']:g} | {r['max_abs_diff']['pred_boxes']:g} |")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("table", choices=["main", "builds", "compare", "mha", "graphcheck", "pairs"])
    p.add_argument("--round")
    args = p.parse_args()
    {"main": main_table, "builds": builds_table, "compare": compare_table, "mha": mha_table, "graphcheck": graphcheck_table, "pairs": pairs_table}[args.table](args.round)


if __name__ == "__main__":
    main()
