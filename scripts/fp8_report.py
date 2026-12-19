"""Markdown tables of the FP8 phase reports, from results/ only.

  interim   640 accuracy: TensorRT and ONNX Runtime, loss against FP16 and INT8 D2 final, Q/DQ nodes (reports/FP8_ara_durum.md)
  layers    layer precision of build 1 of every engine (results/FP8_layer_precision.json, results/layers/)
  speed     latency per configuration and size from one round: model-only, with a CUDA Graph, end-to-end, each with the
            range over the builds, and the change against FP16 and INT8 D2 final of the same round
  main      the single table of the final report
  ids       the results rows behind every number

Latency comes from one round per size (--round640, --round1920, default the newest of each). Per build the median of its three
repeats, then the median over the builds, with the fastest and slowest build in brackets.
"""

import argparse
import json
import re
from collections import defaultdict
from statistics import median

from common import RESULTS_DIR

HI = "1920x1088"
D2_FINAL = "encoder-decoder-noattn-nocoord-entropy-n500"
CONFIGS = ["fp8-full", "fp8-full-coord", "fp8-fp16", "fp8-int8", "fp8-int8-fp16"]
NAMES = {"fp16": "FP16 (AutoCast)", "int8-d2final": "INT8 D2 final", "fp8-full": "fp8-full", "fp8-full-coord": "fp8-full-coord",
         "fp8-fp16": "fp8-fp16", "fp8-int8": "fp8-int8", "fp8-int8-fp16": "fp8-int8-fp16"}
NOTE = re.compile(r"([a-z0-9-]+)-(640|1920), build (\d)\. FP8 round (\d{8}-\d{6}),")



def jsonl(name, base=RESULTS_DIR):
    path = base / name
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


def points(a, b):
    return f(100 * (a - b), 2) if a is not None and b is not None else "–"


# ---------------------------------------------------------------- accuracy

def last(rows):
    return rows[-1] if rows else None


def trt_map(name, size):
    """Newest valid build 1 TensorRT evaluation row of a member: FP16, INT8 D2 final or an FP8 configuration."""
    rows = jsonl("FP8.jsonl")
    if name == "fp16":
        pat = rf"_fp16_tf32-on-({'f1920-' + HI + '-' if size == 1920 else ''}autocast|{HI}-f1920-autocast)(-b1)?_trt-eval_"
    elif name == "int8-d2final":
        pat = rf"_int8_tf32-on-.*{re.escape(D2_FINAL)}(-b1)?_trt-eval_"
    else:
        v = name if size == 640 else f"f1920-{HI}-{name}"
        pat = rf"tf32-on-{re.escape(v)}-b1_trt-eval_"
    hits = [r for r in rows if "_trt-eval_" in r["run_id"] and r["status"] == "valid" and re.search(pat, r["run_id"])
            and (size == 1920) == (HI in r["run_id"])]
    return last(hits)


def ort_map(name, size):
    if name in ("fp16", "int8-d2final"):
        return None
    v = name if size == 640 else f"f1920-{HI}-{name}"
    return last([r for r in jsonl("FP8_ort.jsonl") if r["onnx"].endswith(f"dfine-m_{v}.onnx") and r.get("status") != "invalid"])


def mix(name, size):
    path = RESULTS_DIR / f"FP8_mix_{name if size == 640 else f'f1920-{HI}-{name}'}.json"
    return json.loads(path.read_text()) if path.exists() else None


def interim():
    ref = {n: trt_map(n, 640) for n in ("fp16", "int8-d2final")}
    print("| Yapılandırma | Q/DQ'lu node (FP8 / INT8) | TensorRT mAP50-95 (build 1) | FP16'ya göre (puan) | INT8 D2 final'a göre (puan) | "
          "ONNX Runtime mAP50-95 | TensorRT − ONNX Runtime (puan) | TensorRT run_id | ONNX Runtime kaydı |")
    print("|---|---:|---:|---:|---:|---:|---:|---|---|")
    for n in ("fp16", "int8-d2final", *CONFIGS):
        t, o, m = ref.get(n) or trt_map(n, 640), ort_map(n, 640), mix(n, 640)
        tm, om = t and t["map50_95"], o and o["map50_95"]
        nodes = f"{m['fp8_nodes']} / {m['int8_nodes']}" if m else ("0 / 150" if n == "int8-d2final" else "0 / 0")
        print(f"| {NAMES[n]} | {nodes} | {f(tm, 4) if t else 'engine yok'} | "
              f"{'' if n == 'fp16' else points(tm, ref['fp16']['map50_95'])} | {'' if n == 'int8-d2final' else points(tm, ref['int8-d2final']['map50_95'])} | "
              f"{f(om, 4) if o else '–'} | {points(tm, om)} | {'`' + t['run_id'] + '`' if t else '–'} | "
              f"{'`' + o['onnx'] + '`' if o else '–'} |")


# ---------------------------------------------------------------- layers

def layers():
    data = json.loads((RESULTS_DIR / "FP8_layer_precision.json").read_text())
    print("| Yapılandırma | Layer (toplam) | Tensor tipine göre (protokolün layer_precision_summary'si) | Hesap layer'ı: FP8 | INT8 | FP16 | FP32 | "
          "Fused MHA layer'ı: girdi → çıktı | FP8 niyetli, FP8 kernel'e düşmeyen Conv/MatMul/Gemm | build run_id |")
    print("|---|---:|---|---:|---:|---:|---:|---|---|---|")
    for e in data["engines"]:
        c = e["compute_layers_by_kernel_class"]
        s = ", ".join(f"{k} {v}" for k, v in e["summary"]["layers"].items())
        mha = sorted({f"{'+'.join(sorted(set(l['inputs'])))} → {'+'.join(sorted(set(l['outputs'])))}" for l in e["fused_mha_layers"]})
        miss = [m for m in e["intended_but_not_that_kernel"] if m["op"] in ("Conv", "MatMul", "Gemm") and m["intended"] == "FP8"
                and m["actual"] != "no compute layer of its own"]
        miss_text = "; ".join(f"{m['node'].split('/model/')[-1]} → {m['actual']}" for m in miss) or "yok"
        print(f"| {e['config']} | {e['layers']} | {s} | {c.get('FP8', 0)} | {c.get('INT8', 0)} | {c.get('Half', 0)} | {c.get('Float', 0)} | "
              f"{', '.join(mha) or 'yok'} | {miss_text} | `{e['build_run_id']}` |")


# ---------------------------------------------------------------- speed

def latest_round(size):
    rounds = {m.group(4) for r in jsonl("FP8.jsonl") if (m := NOTE.search(r.get("note") or "")) and m.group(2) == str(size)}
    return max(rounds) if rounds else None


def latency(size, round_id):
    """name -> {"model"|"e2e"|"plain"|"graph"|"mem"|"builds": build -> [repeat medians]}."""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in jsonl("FP8.jsonl"):
        m = NOTE.search(r.get("note") or "")
        if m and m.group(4) == round_id and m.group(2) == str(size) and "_trt-latency_" in r["run_id"] and r["status"] == "valid":
            d, b = out[m.group(1)], int(m.group(3))
            d["model"][b].append(r["lat_model_median_ms"])
            d["e2e"][b].append(r["lat_e2e_median_ms"])
            if r["run_id"].endswith("_r1"):
                d["mem"][b].append(r["gpu_mem_mb"])
            d["size_mb"][b] = [r["engine_size_mb"]]
    for r in jsonl("FP8_graph.jsonl"):
        if r["status"] == "valid" and r["round"] == round_id:
            name, s = r["config"].rsplit("-", 1)
            if s == str(size):
                out[name][r["mode"]][r["build"]].append(r["lat_model_median_ms"])
    return out


def speed(size, round_id):
    round_id = round_id or latest_round(size)
    lat = latency(size, round_id)
    print(f"Tur: {round_id}, girdi {size}\n")
    print("| Yapılandırma | Model-only (ms) [build aralığı] | Graph'lı model-only (ms) [build aralığı] | End-to-end (ms) [build aralığı] | "
          "Model-only, FP16'ya göre | Graph'lı, FP16'ya göre | Model-only, INT8 D2 final'a göre | Graph'lı, INT8 D2 final'a göre | GPU belleği (MiB) [build aralığı] | Engine (MiB) [build aralığı] |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    ref = {k: lat.get(k) for k in ("fp16", "int8-d2final")}
    rs = {k: (stats(v["model"]), stats(v["graph"])) if v else (None, None) for k, v in ref.items()}
    for n in ("fp16", "int8-d2final", *CONFIGS):
        d = lat.get(n)
        if not d:
            continue
        m, g, e, mem, sz = (stats(d[k]) for k in ("model", "graph", "e2e", "mem", "size_mb"))
        print(f"| {NAMES[n]} | {span(m)} | {span(g)} | {span(e)} | {'' if n == 'fp16' else pct(m, rs['fp16'][0])} | "
              f"{'' if n == 'fp16' else pct(g, rs['fp16'][1])} | {'' if n == 'int8-d2final' else pct(m, rs['int8-d2final'][0])} | "
              f"{'' if n == 'int8-d2final' else pct(g, rs['int8-d2final'][1])} | {span(mem, 0)} | {span(sz, 1)} |")
    off = [r["clock_samples_off_lock"] for r in jsonl("FP8_graph.jsonl") if r["status"] == "valid" and r["round"] == round_id
           and r["config"].endswith(f"-{size}")]
    rows = [r for r in jsonl("FP8.jsonl") if (m := NOTE.search(r.get("note") or "")) and m.group(4) == round_id and m.group(2) == str(size)
            and "_trt-latency_" in r["run_id"]]
    offl = [int(x.group(1)) for r in rows if (x := re.search(r"off the locked value during the repeat: (\d+) of", r["note"]))]
    print(f"\nlatency.py tekrarı: {len(rows)}, kilitten sapan saat örneği olan: {sum(x > 0 for x in offl)}. "
          f"Graph ölçümü tekrarı: {len(off)}, kilitten sapan saat örneği olan: {sum(x > 0 for x in off)}.")
    return lat


def main_table(r640, r1920):
    lat = {640: latency(640, r640 or latest_round(640)), 1920: latency(1920, r1920 or latest_round(1920))}
    ref = {s: {k: lat[s].get(k) for k in ("fp16", "int8-d2final")} for s in lat}
    layers_data = {e["config"]: e for e in json.loads((RESULTS_DIR / "FP8_layer_precision.json").read_text())["engines"]}
    print("| Yapılandırma | mAP 640 | mAP 1920 | FP16'ya göre kayıp 640 (puan) | FP16'ya göre kayıp 1920 (puan) | "
          "640 model-only / graph'lı (ms) | 1920 model-only / graph'lı (ms) | 640: FP16'ya göre (model-only / graph'lı) | "
          "1920: FP16'ya göre | 640: INT8 D2 final'a göre | 1920: INT8 D2 final'a göre | Hesap layer'ı FP8 / INT8 / FP16 / FP32 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    refmap = {s: trt_map("fp16", s) for s in (640, 1920)}
    for n in ("fp16", "int8-d2final", *CONFIGS):
        cells, diff = {}, {}
        for s in (640, 1920):
            d = lat[s].get(n)
            m, g = (stats(d["model"]), stats(d["graph"])) if d else (None, None)
            cells[s] = f"{f(m[0]) if m else 'ölçülmedi'} / {f(g[0]) if g else 'ölçülmedi'}"
            for k in ("fp16", "int8-d2final"):
                r = ref[s][k]
                rm, rg = (stats(r["model"]), stats(r["graph"])) if r else (None, None)
                diff[(s, k)] = "" if n == k else f"{pct(m, rm)} / {pct(g, rg)}"
        t6, t19 = trt_map(n, 640), trt_map(n, 1920)
        e = layers_data.get(n)
        c = e["compute_layers_by_kernel_class"] if e else {}
        lay = f"{c.get('FP8', 0)} / {c.get('INT8', 0)} / {c.get('Half', 0)} / {c.get('Float', 0)}" if e else "–"
        print(f"| {NAMES[n]} | {f(t6 and t6['map50_95'], 4)} | {f(t19 and t19['map50_95'], 4)} | "
              f"{'' if n == 'fp16' else points(t6 and t6['map50_95'], refmap[640] and refmap[640]['map50_95'])} | "
              f"{'' if n == 'fp16' else points(t19 and t19['map50_95'], refmap[1920] and refmap[1920]['map50_95'])} | "
              f"{cells[640]} | {cells[1920]} | {diff[(640, 'fp16')]} | {diff[(1920, 'fp16')]} | {diff[(640, 'int8-d2final')]} | {diff[(1920, 'int8-d2final')]} | {lay} |")


DIAG = [("fp8-fp16", "backbone FP16, encoder+decoder FP8, attention FP16"), ("fp8-attn", "backbone FP16, encoder+decoder FP8, attention FP8"),
        ("fp8-bb", "backbone FP8, encoder+decoder FP8, attention FP16"), ("fp8-full", "backbone FP8, encoder+decoder FP8, attention FP8")]


def diag():
    ref = trt_map("fp16", 640)["map50_95"]
    print("| Yapılandırma | Backbone / encoder+decoder / attention | mAP50-95 TensorRT 640 (build 1) | FP16'ya göre (puan) | run_id |\n|---|---|---:|---:|---|")
    for n, what in DIAG:
        t = trt_map(n, 640)
        print(f"| {n} | {what} | {f(t and t['map50_95'], 4)} | {points(t and t['map50_95'], ref)} | `{t['run_id'] if t else '–'}` |")


def graphcheck():
    rows = [r for r in jsonl("FP8_graph_check.jsonl") if r["status"] == "valid"]
    print("| Engine | Girdi | Bayt bayt aynı girdi | En büyük mutlak fark |\n|---|---:|---:|---|")
    for r in rows:
        print(f"| `{r['engine'].removeprefix('engines/')}` | {r['inputs']} | {r['byte_identical_inputs']} | {r['max_abs_diff']} |")


def ids():
    print("| Ne | run_id |\n|---|---|")
    for s in (640, 1920):
        for n in ("fp16", "int8-d2final", *CONFIGS):
            t = trt_map(n, s)
            if t:
                print(f"| mAP {NAMES[n]} {s}, TensorRT build 1 | `{t['run_id']}` |")
            o = ort_map(n, s)
            if o:
                print(f"| mAP {NAMES[n]} {s}, ONNX Runtime | `{o['label']}` ({o['onnx']}) |")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("table", choices=["interim", "layers", "speed", "main", "ids", "diag", "graphcheck"])
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--round", default="")
    p.add_argument("--round640", default="")
    p.add_argument("--round1920", default="")
    args = p.parse_args()
    simple = {"interim": interim, "layers": layers, "ids": ids, "diag": diag, "graphcheck": graphcheck}
    if args.table in simple:
        simple[args.table]()
    elif args.table == "speed":
        speed(args.size, args.round)
    else:
        main_table(args.round640, args.round1920)


if __name__ == "__main__":
    main()
