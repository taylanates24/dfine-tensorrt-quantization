"""Print the D1 report tables as Markdown (Turkish headers) from files in results/. No number is typed by hand.

Latency values of a configuration are the median of its three repeats; the range over the repeats is in brackets.
Speedup and mAP difference use the TensorRT FP32 engine with TF32 off as the base.
GPU memory is the value of repeat 1, as docs/protocol.md says.
"""

import argparse
import csv
import json
import re

import numpy as np

from common import RESULTS_DIR, reported_memory

NOISE_POINTS = 0.02  # mAP noise floor in points, set by the project owner
TORCH = "PyTorch FP32"
BASE = "TensorRT FP32, TF32 kapalı"
ORDER = [TORCH, BASE, "TensorRT FP32, TF32 açık", "TensorRT FP16 (AutoCast, gerçek görüntü)",
         "TensorRT FP16 (autocast_random)"]


def config(r):
    if "_torch-" in r["run_id"]:
        return TORCH
    if r["precision"] == "fp32":
        return BASE if r["tf32"] == "off" else ORDER[2]
    return ORDER[4] if "autocast-random" in r["run_id"] else ORDER[3]


def load(experiment):
    return [r for r in map(json.loads, open(RESULTS_DIR / f"{experiment}.jsonl")) if r["status"] == "valid"]


def table(head, rows):
    print("| " + " | ".join(head) + " |")
    print("|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|")
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()


def spread(rows, key, digits=2):
    v = [r[key] for r in rows]
    return f"{np.median(v):.{digits}f} ({min(v):.{digits}f}–{max(v):.{digits}f})"


def gpu_rows(run_id, phase):
    with open(RESULTS_DIR / "timings" / f"{run_id}_gpu.csv") as f:
        return [r for r in csv.DictReader(f) if r["phase"] == phase]


def engine_of(r):
    return re.search(r"engine (\S+_trt-build_[\d-]+)\.", r["note"]).group(1)


def seen(v):
    return "–".join(f"{x:.0f}" for x in ((min(v), max(v)) if min(v) != max(v) else (min(v),)))


def get(name):
    return json.loads((RESULTS_DIR / f"{name}.json").read_text())


def memory(v):
    return next(f"{m:.0f}" for m in map(reported_memory, v) if m is not None)


def latency_row(c, v):
    return [c, *(spread(v, k) for k in ("lat_model_median_ms", "lat_model_p95_ms", "lat_e2e_median_ms", "lat_e2e_p95_ms")),
            spread(v, "throughput", 1), memory(v),
            f"`{re.sub(r'_r1$', '', v[0]['run_id'])}_r1..r3`"]


LATENCY_HEAD = ["Yapılandırma", "Model medyan (ms)", "Model p95 (ms)", "E2E medyan (ms)", "E2E p95 (ms)",
                "Throughput (görüntü/s)", "GPU bellek (MiB)", "run_id"]


# NVML clock event reasons. Idle and reliability are not power or thermal limits, see nvidia-smi --help-query-gpu.
IDLE, POWER_OR_THERMAL, RELIABILITY = 0x1, 0x4 | 0x8 | 0x20 | 0x40 | 0x80, 0x400


def compare_clocks():
    """Locked and default clock side by side, for the configurations measured in both modes on the same engine."""
    runs = {}
    for r in load("D1"):
        if r["lat_model_median_ms"] is not None:
            key = TORCH if "_torch-" in r["run_id"] else engine_of(r)
            runs.setdefault((config(r), key, r["clock_mode"]), []).append(r)
    pairs = {c: (k, runs[c, k, "locked"], v) for (c, k, mode), v in runs.items() if mode == "default"}
    if set(pairs) != set(ORDER[:4]) or any(len(x) != 3 for _, a, b in pairs.values() for x in (a, b)):
        raise SystemExit("expected 4 configurations with 3 repeats in both modes")
    med = lambda c, side, k: float(np.median([r[k] for r in pairs[c][side]]))
    samples = lambda c, side, phase, k: [float(x[k]) for r in pairs[c][side] for x in gpu_rows(r["run_id"], phase)]

    print("#### Kilitli ve varsayılan saat yan yana\n")
    for k, title in (("lat_model_median_ms", "Model-only"), ("lat_e2e_median_ms", "End-to-end")):
        out = []
        for c in ORDER[:4]:
            a, b = med(c, 1, k), med(c, 2, k)
            out.append([c, f"{a:.2f}", f"{b:.2f}", f"{100 * (b / a - 1):+.1f}%", f"{med(BASE, 1, k) / a:.2f}×", f"{med(BASE, 2, k) / b:.2f}×"])
        table([title, "Kilitli (ms)", "Varsayılan (ms)", "Süre farkı", "Hızlanma, kilitli", "Hızlanma, varsayılan"], out)

    print("#### Varsayılan saatte core saati\n")
    out = []
    for phase, title in (("model", "model-only"), ("e2e", "end-to-end")):
        for c in ORDER[:4]:
            mhz, ev = samples(c, 2, phase, "gr_mhz"), [int(x) for x in samples(c, 2, phase, "event_reasons")]
            share = lambda mask: f"{100 * np.mean([x & mask != 0 for x in ev]):.0f}%"
            per_repeat = [np.median([float(x["gr_mhz"]) for x in gpu_rows(r["run_id"], phase)]) for r in pairs[c][2]]
            out.append([c, title, f"{med(c, 2, 'lat_model_median_ms' if phase == 'model' else 'lat_e2e_median_ms'):.2f}", str(len(mhz)),
                        f"{np.median(mhz):.0f}", f"{min(mhz):.0f}–{max(mhz):.0f}", " / ".join(f"{x:.0f}" for x in per_repeat),
                        f"{np.median(samples(c, 2, phase, 'power_w')):.0f}", f"{max(samples(c, 2, phase, 'temp_c')):.0f}",
                        share(IDLE), share(RELIABILITY), share(POWER_OR_THERMAL)])
    table(["Yapılandırma", "Bölüm", "Medyan süre (ms)", "Örnek", "Core medyanı (MHz)", "Core aralığı (MHz)", "Tekrar medyanları (MHz)",
           "Güç medyanı (W)", "En yüksek sıcaklık (°C)", "Idle bildiren", "Reliability bildiren", "Güç/ısı sınırı bildiren"], out)

    print("#### Saat testi, varsayılan saat\n")
    r, out = get("clock_probe_D1-default"), []
    n = r["no_cuda"]
    out.append(["CUDA yok, boşta", str(n["samples"]), "/".join(map(str, n["gr_mhz_seen"])), "", "/".join(map(str, n["mem_mhz_seen"])), "", ""])
    for k, v in r["loads"].items():
        g, w = v["gr_mhz_min_median_max"], v["power_w_min_median_max"]
        out.append([k, str(v["samples"]), seen(g), f"{g[1]:.0f}", seen(v["mem_mhz_min_median_max"]), f"{w[1]:.0f} / {w[2]:.0f}",
                    ", ".join(map(str, v["event_reasons_seen"]))])
    table(["Yük", "Örnek", "Core (MHz)", "Core medyanı", "Bellek (MHz)", "Güç medyan / en yüksek (W)", "Olay kodları"], out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clock-mode", choices=["locked", "default"], default="locked")
    p.add_argument("--only-latency", action="store_true")
    p.add_argument("--compare-clocks", action="store_true", help="only the tables that compare locked and default")
    args = p.parse_args()
    if args.compare_clocks:
        return compare_clocks()
    d0, d1 = load("D0"), load("D1")

    build = {config(r): r for r in d1 if "trt-build" in r["run_id"]}  # the last valid build is the main engine
    main_ids = {r["run_id"] for r in build.values()}
    is_main = lambda r: "_torch-" in r["run_id"] or engine_of(r) in main_ids
    acc, lat, other_acc, other_lat = {}, {}, {}, {}
    for r in d1:
        c = config(r)
        if r["map50_95"] is not None:
            if is_main(r):
                acc[c] = r
            else:
                other_acc[engine_of(r)] = r
        if r["lat_model_median_ms"] is not None and r["clock_mode"] == args.clock_mode:
            (lat.setdefault(c, []) if is_main(r) else other_lat.setdefault(engine_of(r), [])).append(r)
    acc[TORCH] = [r for r in d0 if "torch-eval" in r["run_id"]][-1]
    for k, v in [*lat.items(), *other_lat.items()]:
        if len(v) != 3:
            raise SystemExit(f"{k}: expected 3 repeats, found {len(v)}")
    med = lambda c, k: np.median([r[k] for r in lat[c]])
    base = acc[BASE]["map50_95"]

    if not args.only_latency:
        print("#### Ana tablo, kilitli saat\n")
        out = []
        for c in ORDER:
            a, v, b = acc[c], lat[c], build.get(c)
            m = lambda k: f"{np.median([r[k] for r in v]):.2f}"
            layers = b["layer_precision_summary"]["layers"] if b else {}
            out.append([c, *(f"{a[k]:.4f}" for k in ("map50_95", "map50", "ap_small", "ap_medium", "ap_large")),
                        *(m(k) for k in ("lat_model_median_ms", "lat_model_p95_ms", "lat_e2e_median_ms", "lat_e2e_p95_ms")),
                        f"{np.median([r['throughput'] for r in v]):.1f}", memory(v),
                        f"{b['engine_size_mb']:.1f}" if b else "", f"{b['build_time_s']:.1f}" if b else "",
                        ", ".join(f"{k} {n}" for k, n in layers.items() if k not in ("sync", "noop"))])
        table(["Yapılandırma", "mAP50-95", "mAP50", "AP small", "AP medium", "AP large", "Model medyan (ms)", "Model p95 (ms)",
               "E2E medyan (ms)", "E2E p95 (ms)", "Throughput (görüntü/s)", "GPU bellek (MiB)", "Engine (MiB)",
               "Build (s)", "Layer precision"], out)

        print("#### mAP50-95 farkı (taban: TensorRT FP32, TF32 kapalı)\n")
        out = []
        for c in ORDER:
            d = 100 * (acc[c]["map50_95"] - base)
            out.append([c, "taban" if c == BASE else f"{d:+.3f}",
                        "" if c == BASE else "evet" if abs(d) < NOISE_POINTS else "hayır", f"`{acc[c]['run_id']}`"])
        table(["Yapılandırma", "Fark (puan)", f"{NOISE_POINTS} puanlık gürültü tabanının altında mı?", "Doğruluk run_id"], out)

        print("#### Engine'ler\n")
        out = []
        for c in ORDER[1:]:
            r, s = build[c], build[c]["layer_precision_summary"]
            out.append([c, f"{r['engine_size_mb']:.1f}", f"{r['build_time_s']:.1f}",
                        ", ".join(f"{k} {v}" for k, v in s["layers"].items()), str(s["tf32_kernels"]), f"`{r['run_id']}`"])
        table(["Engine", "Boyut (MiB)", "Build (s)", "Layer tipleri", "TF32 kernel", "run_id"], out)

    print(f"#### Latency ve bellek, clock_mode `{args.clock_mode}`\n")
    table(LATENCY_HEAD, [latency_row(c, lat[c]) for c in ORDER if c in lat])

    print("#### Hızlanma (taban: TensorRT FP32, TF32 kapalı)\n")
    table(["Yapılandırma", "Model-only", "End-to-end", "E2E − model medyanı (ms)"],
          [[c, *(f"{med(BASE, k) / med(c, k):.2f}×" for k in ("lat_model_median_ms", "lat_e2e_median_ms")),
            f"{med(c, 'lat_e2e_median_ms') - med(c, 'lat_model_median_ms'):.2f}"] for c in ORDER if c in lat])

    print("#### Ölçüm sırasında GPU (model-only ve end-to-end bölümleri, üç tekrar)\n")
    out = []
    for c in ORDER:
        if c in lat:
            g = [x for r in lat[c] for ph in ("model", "e2e") for x in gpu_rows(r["run_id"], ph)]
            m = [x for r in lat[c] for x in gpu_rows(r["run_id"], "model")]
            col = lambda k, rows=g: [float(x[k]) for x in rows]
            limited = sum(int(float(x["event_reasons"])) & POWER_OR_THERMAL != 0 for x in g)
            out.append([c, f"{med(c, 'lat_model_median_ms'):.2f}", str(len(g)), seen(col("gr_mhz")), seen(col("mem_mhz")),
                        f"{np.median(col('power_w', m)):.0f}", f"{max(col('power_w')):.0f}", f"{max(col('temp_c')):.0f}", str(limited)])
    table(["Yapılandırma", "Model medyan (ms)", "Örnek", "Core saati (MHz)", "Bellek saati (MHz)", "Güç, model-only medyan (W)",
           "Güç, en yüksek (W)", "Sıcaklık, en yüksek (°C)", "Sınırlama bildiren örnek"], out)

    print("#### Çıkarım sürelerinin dağılımı (model-only)\n")
    out = []
    for c in ORDER:
        for r in lat.get(c, []):
            with open(RESULTS_DIR / "timings" / f"{r['run_id']}.csv") as f:
                ms = np.array([float(x["ms"]) for x in csv.DictReader(f) if x["phase"] == "model"])
            q = np.percentile(ms, [5, 50, 95, 99])
            out.append([c, r["run_id"][-2:], *(f"{x:.2f}" for x in q), f"{ms.max():.2f}",
                        f"{100 * np.mean(ms > 1.25 * q[1]):.1f}%",
                        " / ".join(f"{np.median(x):.2f}" for x in np.array_split(ms, 4))])
    table(["Yapılandırma", "Tekrar", "p5", "Medyan", "p95", "p99", "En uzun", "Medyanın 1,25 katını aşan", "Dört çeyreğin medyanı"], out)

    if args.only_latency or args.clock_mode != "locked":
        return

    print("#### Aynı ONNX'ten iki build, kilitli saat\n")
    out = []
    for c in ORDER[1:3]:
        olds = [k for k in other_lat if f"tf32-{build[c]['tf32']}" in k]
        for eng, tag in [(build[c]["run_id"], "ana"), *((k, "önceki") for k in olds)]:
            v = lat[c] if tag == "ana" else other_lat[eng]
            a = acc[c] if tag == "ana" else other_acc[eng]
            b = next(r for r in d1 if r["run_id"] == eng)
            s = b["layer_precision_summary"]
            out.append([c, tag, spread(v, "lat_model_median_ms"), f"{a['map50_95']:.5f}", f"{b['engine_size_mb']:.1f}",
                        str(sum(s["layers"].values())), str(s["tf32_kernels"]), f"`{eng}`"])
    table(["Yapılandırma", "Build", "Model medyan (ms)", "mAP50-95", "Boyut (MiB)", "Layer", "TF32 kernel", "Engine run_id"], out)

    print("#### Çıktı karşılaştırmaları (en büyük mutlak fark)\n")
    out = []
    for name, label in (("onnx_vs_torch-cuda", "ONNX Runtime / PyTorch CUDA"),
                        ("onnx_vs_torch-cuda-notf32", "ONNX Runtime / PyTorch CUDA, cuDNN TF32 kapalı"),
                        ("onnx_vs_torch-cpu", "ONNX Runtime / PyTorch CPU"),
                        ("trt-fp32-off_vs_torch-cuda-notf32", "TRT FP32 TF32 kapalı / PyTorch CUDA, cuDNN TF32 kapalı"),
                        ("trt-fp32-on_vs_off", "TRT FP32 TF32 açık / kapalı"),
                        ("fp16-autocast_vs_trt-fp32-off", "TRT FP16 AutoCast / TRT FP32 TF32 kapalı"),
                        ("fp16-autocast-random_vs_trt-fp32-off", "TRT FP16 autocast_random / TRT FP32 TF32 kapalı")):
        r = get(f"compare_D1_{name}")
        d = r["max_abs_diff"]
        far = sum(x["confident_boxes"] > 0.01 for x in r["per_image"] if x["finite"])
        out.append([label, str(r["images"]), str(sum(r["non_finite_values"].values())),
                    *(f"{d[v][t]:.2g}" for v in ("by_index", "matched", "matched_confident") for t in ("pred_logits", "pred_boxes")),
                    str(far), f"`compare_D1_{name}.json`"])
    table(["Karşılaştırma", "Görüntü", "NaN+inf", "Sırayla: logit", "kutu", "Eşleşmiş: logit", "kutu",
           "Eşleşmiş, skor ≥ 0,3: logit", "kutu", "Kutu farkı > 0,01 olan görüntü", "Dosya"], out)

    print("#### Kilit testi\n")
    out = []
    for f in ("clock_probe_D1", "clock_probe_D1-mem"):
        r = get(f)
        if "no_cuda" in r:
            n = r["no_cuda"]
            out.append(["CUDA yok, boşta", str(n["samples"]), "/".join(map(str, n["gr_mhz_seen"])), "/".join(map(str, n["mem_mhz_seen"])), "", "", "", f"`{f}.json`"])
        for k, v in r["loads"].items():
            lim = sum(x & ~1 != 0 for x in v["event_reasons_seen"])
            out.append([k, str(v["samples"]), seen(v["gr_mhz_min_median_max"]), seen(v["mem_mhz_min_median_max"]),
                        f"{v['power_w_min_median_max'][1]:.0f} / {v['power_w_min_median_max'][2]:.0f}",
                        f"{v['temp_c_min_median_max'][2]:.0f}", "var" if lim else "yok", f"`{f}.json`"])
    table(["Yük", "Örnek", "Core (MHz)", "Bellek (MHz)", "Güç medyan / en yüksek (W)", "En yüksek sıcaklık (°C)", "Sınırlama", "Dosya"], out)

    print("#### Bellek büyümesi, adım adım\n")
    out = []
    for f in ("memory_growth_D1_fp32_tf32-off", "memory_growth_D1_fp16_tf32-on-autocast"):
        for x in get(f)["rows"]:
            if not x["step"].startswith("e2e"):
                out.append([f"`{f}.json`", x["step"], *(f"{x[k]:.0f}" for k in ("cudaMemGetInfo_delta_mib", "torch_reserved_delta_mib", "outside_torch_mib"))])
    table(["Dosya", "Adım", "cudaMemGetInfo farkı (MiB)", "Torch'un tuttuğu (MiB)", "Torch dışı (MiB)"], out)

    print("#### AutoCast\n")
    cmp_ = get("autocast_compare_D1")
    out = []
    for key, f, label in (("real", "autocast_D1", "128 gerçek görüntü"), ("random", "autocast_random_D1", "Rastgele girdi")):
        r = get(f)
        out.append([label, str(r["nodes_total"]), str(r["nodes_fp32"]), str(cmp_["fp32_nodes_with_float_tensors"][key]),
                    ", ".join(f"{k} {v}" for k, v in r["fp32_by_reason"].items()), f"{r['seconds']:.0f}", f"`{f}.json`"])
    table(["Girdi", "Node", "FP32'de kalan", "Bunlardan float tensörlü", "Neden", "Süre (s)", "Dosya"], out)

    print("#### Kayıt ekinin etkisi (model-only, batch 1, kilitli saat)\n")
    out = []
    for f in ("recording_check_D1_torch", "recording_check_D1_tf32-on-autocast_trt"):
        r = get(f)
        d = r["paired_diff_on_minus_off_ms"]
        out.append([TORCH if "torch" in f else ORDER[3], f"{r['pairs']} × {r['iters_per_block']}",
                    f"{r['median_of_block_medians_on_ms']:.3f}", f"{r['median_of_block_medians_off_ms']:.3f}",
                    f"{d['median']:+.3f} ({d['min']:+.3f} … {d['max']:+.3f})", "–".join(f"{x:.3f}" for x in r["off_block_spread_ms"]), f"`{f}.json`"])
    table(["Yapılandırma", "Çift × çıkarım", "Kayıt açık (ms)", "Kayıt kapalı (ms)", "Çift farkı, medyan (aralık)", "Kapalı blokların aralığı", "Dosya"], out)


if __name__ == "__main__":
    main()
