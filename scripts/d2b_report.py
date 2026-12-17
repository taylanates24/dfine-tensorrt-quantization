"""Markdown tables of D2b (1920x1088) from files in results/, with the speedups of the same configurations at 640x640.

Latency: median of the builds' medians, in brackets the smallest and largest build. Speedup = old time / new time.
GPU power: median of the NVML samples inside the timed model-only (or end-to-end) phase, then over repeats and builds.
"""

import csv
import re
from collections import defaultdict
from statistics import median

from common import RESULTS_DIR
from d2_kademeli import BLOCKS, jsonl
from d2_reformat import analyze
from layer_precision import layer_precision

FINAL = "encoder-decoder-noattn-nocoord-entropy-n500"
NAMES = {"fp32": "FP32 (TF32 kapalı)", "fp16": "FP16", "int8": "INT8 (encoder + decoder)"}


def f(v, n=3):
    return f"{v:.{n}f}".replace(".", ",")


def sessions(rows):
    """Build -> rows of its newest latency session."""
    out = defaultdict(list)
    for r in rows:
        out[r["run_id"].rsplit("_r", 1)[0]].append(r)
    return {re.sub(r"_\d{8}-\d{6}$", "", k): v for k, v in sorted(out.items(), key=lambda x: x[0][-15:])}


def power(run_id, phase):
    with open(RESULTS_DIR / "timings" / f"{run_id}_gpu.csv") as fh:
        return median(float(x["power_w"]) for x in csv.DictReader(fh) if x["phase"] == phase)


def stats(builds, value):
    v = [median(value(r) for r in rows) for rows in builds.values()]
    return median(v), min(v), max(v)


def latency_rows():
    """(resolution, precision) -> builds."""
    ok = lambda r: r["status"] == "valid" and r["lat_model_median_ms"] is not None and r["clock_mode"] == "locked" and r["batch"] == 1
    d2b = [r for r in jsonl("D2b.jsonl") if ok(r)]
    steps = [r for r in jsonl("D2_kademeli.jsonl") if ok(r)]
    d1b = [r for r in jsonl("D1b.jsonl") if ok(r) and r["env"] == "wsl2"]
    return {("1920x1088", p): sessions([r for r in d2b if r["precision"] == p]) for p in NAMES} | {
        ("640x640", "fp32"): sessions([r for r in d1b if r["precision"] == "fp32" and "tf32-off" in r["run_id"] and "_trt-" in r["run_id"]]),
        ("640x640", "fp16"): sessions([r for r in steps if r["precision"] == "fp16"]),
        ("640x640", "int8"): sessions([r for r in steps if f"tf32-on-{FINAL}-b" in r["run_id"]])}


def main():
    rows = [r for r in jsonl("D2b.jsonl") if r["status"] == "valid"]
    evals = {r["precision"]: r for r in rows if r["map50_95"] is not None}
    builds = {p: [r for r in rows if r["precision"] == p and "_trt-build_" in r["run_id"]] for p in NAMES}
    lat = latency_rows()
    span = lambda s: f"{f(s[0])} [{f(s[1])}–{f(s[2])}]"
    model = {k: stats(v, lambda r: r["lat_model_median_ms"]) for k, v in lat.items()}
    e2e = {k: stats(v, lambda r: r["lat_e2e_median_ms"]) for k, v in lat.items()}

    def share(p):
        from common import LAYERS_DIR
        import json

        c = defaultdict(int)
        for x in json.loads((LAYERS_DIR / f"{builds[p][0]['run_id']}.json").read_text())["Layers"]:
            c[layer_precision(x)] += 1
        total = sum(v for k, v in c.items() if k not in ("sync", "noop"))
        return f"%{f(100 * sum(v for k, v in c.items() if 'Int8' in k) / total, 1)} (%{f(100 * c['Int8'] / total, 1)})"

    print("| Yapılandırma | mAP50-95 | FP16'ya fark (puan) | Model-only (ms) [build aralığı] | End-to-end (ms) [build aralığı] | FP16'ya göre hızlanma, model-only | "
          "FP16'ya göre hızlanma, end-to-end | GPU gücü, model-only (W) | GPU belleği (MiB) | INT8 içeren layer (yalnızca INT8) |")
    print("|---|" + "---:|" * 9)
    base = ("1920x1088", "fp16")
    for p, name in NAMES.items():
        k = ("1920x1088", p)
        watt = stats(lat[k], lambda r: power(r["run_id"], "model"))[0]
        mem = median(r["gpu_mem_mb"] for b in lat[k].values() for r in b if r["run_id"].endswith("_r1"))
        print(f"| {name} | {f(evals[p]['map50_95'], 4)} | {f((evals[p]['map50_95'] - evals['fp16']['map50_95']) * 100, 2)} | {span(model[k])} | {span(e2e[k])} | "
              f"{f(model[base][0] / model[k][0], 2)}x | {f(e2e[base][0] / e2e[k][0], 2)}x | {f(watt, 0)} | {f(mem, 0)} | {share(p)} |")

    print("\n| Yapılandırma | Runtime | mAP50-95 | mAP50 | AP small | AP medium | AP large |\n|---|---|---:|---:|---:|---:|---:|")
    ap = ("map50_95", "map50", "ap_small", "ap_medium", "ap_large")
    for p, name in NAMES.items():
        print(f"| {name} | TensorRT | " + " | ".join(f(evals[p][k], 4) for k in ap) + " |")
    ort = [r for r in jsonl("D2b_ort.jsonl") if r.get("status") != "invalid"][-1]
    print("| INT8, aynı Q/DQ ONNX | ONNX Runtime | " + " | ".join(f(ort[k], 4) for k in ap) + " |")
    print(f"\nTensorRT − ONNX Runtime: {f((evals['int8']['map50_95'] - ort['map50_95']) * 100, 2)} puan.")

    print("\n| Çözünürlük | FP32 → FP16, model-only | FP16 → INT8, model-only | FP16 → INT8, süre farkı | FP32 → FP16, end-to-end | FP16 → INT8, end-to-end | "
          "FP32 (ms) | FP16 (ms) | INT8 (ms) | GPU gücü FP32 / FP16 / INT8 (W) |\n|---|" + "---:|" * 9)
    for res in ("640x640", "1920x1088"):
        m, e = ({p: t[(res, p)][0] for p in NAMES} for t in (model, e2e))
        watts = " / ".join(f(stats(lat[(res, p)], lambda r: power(r["run_id"], "model"))[0], 0) for p in NAMES)
        print(f"| {res} | {f(m['fp32'] / m['fp16'], 2)}x | {f(m['fp16'] / m['int8'], 2)}x | %{f((m['int8'] / m['fp16'] - 1) * 100, 1)} | {f(e['fp32'] / e['fp16'], 2)}x | "
              f"{f(e['fp16'] / e['int8'], 2)}x | {f(m['fp32'])} | {f(m['fp16'])} | {f(m['int8'])} | {watts} |")

    print("\n| Çözünürlük | Yapılandırma | Backbone (ms) | Encoder (ms) | Decoder (ms) | Paylar (backbone / encoder / decoder) | Reformat layer | Reformat süresi (ms) | Reformat payı |")
    print("|---|---|" + "---:|" * 7)
    prof = {r["engine"]: r for r in [*jsonl("D2_kademeli_profile.jsonl"), *jsonl("D2b_profile.jsonl")] if r["status"] == "valid"}
    pats = [("640x640", "fp16", r"/D1b?_dfine-m_fp16"), ("640x640", "int8", rf"tf32-on-{FINAL}-b\d_"),
            *(("1920x1088", p, rf"/D2b_dfine-m_{p}_") for p in NAMES)]
    for res, p, pat in pats:
        rs = [r for e, r in prof.items() if re.search(pat, e)]
        b = {x: median(r["block_ms"].get(x, 0) for r in rs) for x in BLOCKS}
        total = median(r["total_ms"] for r in rs)
        an = [analyze(r["engine"], {x["layer"]: x["ms"] for x in r["layers"]}) for r in rs]
        ms = median(sum(x["ms"] or 0 for x in a["reformats"]) for a in an)
        print(f"| {res} | {NAMES[p]} | " + " | ".join(f(b[x]) for x in BLOCKS) + " | " + " / ".join(f"%{f(100 * b[x] / total, 0)}" for x in BLOCKS)
              + f" | {median(len(a['reformats']) for a in an):g} | {f(ms)} | %{f(100 * ms / total, 1)} |")

    print("\n| Yapılandırma | Build | Build süresi (s) | Engine (MiB) | clock_mode | Build run_id | Latency run_id (`_r1`–`_r3`) |\n|---|---:|---:|---:|---|---|---|")
    for p, name in NAMES.items():
        for i, r in enumerate(builds[p], 1):
            ids = next(v[0]["run_id"].rsplit("_r", 1)[0] for k, v in lat[("1920x1088", p)].items() if re.search(rf"-b{i}_trt-latency", k))
            print(f"| {name} | {i} | {f(r['build_time_s'], 0)} | {f(r['engine_size_mb'], 1)} | {r['clock_mode']} | `{r['run_id']}` | `{ids}` |")
    print("\n| Yapılandırma | mAP run_id |\n|---|---|")
    for p, name in NAMES.items():
        print(f"| {name} | `{evals[p]['run_id']}` |")


if __name__ == "__main__":
    main()
