"""Tables of the D1b report, in Turkish, from results/D1b* only.

A build's value is the median of its 3 repeats. A cell shows the median of the 3 builds, with the smallest and
largest build value. PyTorch has no builds, its 3 separate processes take their place.
"""

import csv
import json

import numpy as np

from common import RESULTS_DIR, reported_memory

CONFIGS = {"torch": "PyTorch FP32", "fp32": "TensorRT FP32, TF32 kapalı", "fp16": "TensorRT FP16 (AutoCast)"}
ENVS = {"wsl2": "WSL2", "windows": "Windows"}


def table(head, body):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in body:
        print("| " + " | ".join(str(x) for x in r) + " |")
    print()


def spread(v, digits=2):
    return f"{np.median(v):.{digits}f} ({min(v):.{digits}f}–{max(v):.{digits}f})"


def timings(run_id, phase="model"):
    with open(RESULTS_DIR / "timings" / f"{run_id}.csv") as f:
        return np.array([float(r["ms"]) for r in csv.DictReader(f) if r["phase"] == phase])


def gpu(run_id):
    with open(RESULTS_DIR / "timings" / f"{run_id}_gpu.csv") as f:
        return [r for r in csv.DictReader(f) if r["phase"] in ("model", "e2e")]


def main():
    rows = {}
    for line in (RESULTS_DIR / "D1b.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows[r["run_id"]] = r
    seq = [e for e in json.loads((RESULTS_DIR / "D1b_sequence.json").read_text())
           if len(e["run_ids"]) == 3 and all(rows[i]["status"] == "valid" for i in e["run_ids"])]
    runs = {(c, e): [s for s in seq if (s["config"], s["env"]) == (c, e)] for c in CONFIGS for e in ENVS}
    for k, v in runs.items():
        if len(v) != 3:
            raise SystemExit(f"{k}: {len(v)} runs instead of 3")

    def per_build(c, e, fn):
        return [float(np.median([fn(i) for i in s["run_ids"]])) for s in runs[c, e]]

    col = lambda key: lambda i: rows[i][key]
    over = lambda i: 100 * float(np.mean(timings(i) > 1.25 * np.median(timings(i))))

    print("#### Ana tablo: model-only, batch 1\n")
    body = []
    for c in CONFIGS:
        v = {e: {k: per_build(c, e, col(k)) for k in ("lat_model_median_ms", "lat_model_p95_ms")} for e in ENVS}
        for e in ENVS:
            pct = lambda k: f"{100 * (np.median(v['windows'][k]) / np.median(v['wsl2'][k]) - 1):+.1f}%" if e == "windows" else "taban"
            body.append([CONFIGS[c], ENVS[e], spread(v[e]["lat_model_median_ms"]), spread(v[e]["lat_model_p95_ms"]),
                         spread(per_build(c, e, over), 1), pct("lat_model_median_ms"), pct("lat_model_p95_ms")])
    table(["Yapılandırma", "Ortam", "Medyan (ms)", "p95 (ms)", "Medyanın 1,25 katını aşan (%)", "Medyan farkı", "p95 farkı"], body)

    print("#### End-to-end\n")
    body = []
    for c in CONFIGS:
        v = {e: {k: per_build(c, e, col(k)) for k in ("lat_e2e_median_ms", "lat_e2e_p95_ms")} for e in ENVS}
        for e in ENVS:
            pct = lambda k: f"{100 * (np.median(v['windows'][k]) / np.median(v['wsl2'][k]) - 1):+.1f}%" if e == "windows" else "taban"
            body.append([CONFIGS[c], ENVS[e], spread(v[e]["lat_e2e_median_ms"]), spread(v[e]["lat_e2e_p95_ms"]),
                         pct("lat_e2e_median_ms"), pct("lat_e2e_p95_ms")])
    table(["Yapılandırma", "Ortam", "Medyan (ms)", "p95 (ms)", "Medyan farkı", "p95 farkı"], body)

    print("#### Her build\n")
    body = []
    for c in CONFIGS:
        for e in ENVS:
            for s in runs[c, e]:
                m = [rows[i]["lat_model_median_ms"] for i in s["run_ids"]]
                p = [rows[i]["lat_model_p95_ms"] for i in s["run_ids"]]
                body.append([CONFIGS[c], ENVS[e], s["round"], spread(m), spread(p), " / ".join(f"{over(i):.1f}" for i in s["run_ids"]),
                             s["host_cpu_pct_before"], f"`{s['run_ids'][0][:-1]}1..3`", f"`{s['engine']}`" if s["engine"] else ""])
    table(["Yapılandırma", "Ortam", "Tur", "Medyan (ms)", "p95 (ms)", "1,25 katını aşan, r1 / r2 / r3 (%)", "Öncesinde CPU yükü (%)",
           "run_id", "Engine"], body)

    print("#### Çıkarım sürelerinin dağılımı (model-only, 9 tekrar birlikte)\n")
    body = []
    for c in CONFIGS:
        for e in ENVS:
            ids = [i for s in runs[c, e] for i in s["run_ids"]]
            ms = np.concatenate([timings(i) for i in ids])
            q = np.percentile(ms, [1, 5, 25, 50, 75, 95, 99])
            meds = [np.median(timings(i)) for i in ids]
            body.append([CONFIGS[c], ENVS[e], len(ms), *(f"{x:.2f}" for x in q), f"{ms.max():.2f}", f"{q[4] - q[2]:.2f}",
                         f"{min(meds):.2f}–{max(meds):.2f}"])
    table(["Yapılandırma", "Ortam", "Çıkarım", "p1", "p5", "p25", "p50", "p75", "p95", "p99", "En uzun", "p75 − p25", "Tekrar medyanları"], body)

    print("#### Sürelerin tekrar medyanına oranı (model-only)\n")
    body = []
    for c in CONFIGS:
        for e in ENVS:
            t = [timings(i) for s in runs[c, e] for i in s["run_ids"]]
            x = np.concatenate([v / np.median(v) for v in t])
            share = lambda lo, hi: f"{100 * np.mean((x >= lo) & (x < hi)):.1f}"
            slow = [v > 1.25 * np.median(v) for v in t]
            after = sum((v[1:] & v[:-1]).sum() for v in slow) / max(1, sum(v[:-1].sum() for v in slow))
            body.append([CONFIGS[c], ENVS[e], share(0, 1.1), share(1.1, 1.25), share(1.25, 1.6), share(1.6, 99), f"{100 * after:.0f}"])
    table(["Yapılandırma", "Ortam", "< 1,10 (%)", "1,10–1,25 (%)", "1,25–1,60 (%)", "≥ 1,60 (%)",
           "Uzun çıkarımdan sonrakinin de uzun olma oranı (%)"], body)

    print("#### Hızlanma, taban aynı ortamdaki TensorRT FP32, TF32 kapalı\n")
    body = []
    for c in CONFIGS:
        v = lambda conf, e, k: np.median(per_build(conf, e, col(k)))
        body.append([CONFIGS[c]] + [f"{v('fp32', e, k) / v(c, e, k):.2f}×" for k in ("lat_model_median_ms", "lat_e2e_median_ms") for e in ENVS]
                    + [f"{v(c, e, 'lat_e2e_median_ms') - v(c, e, 'lat_model_median_ms'):.2f}" for e in ENVS])
    table(["Yapılandırma", "Model-only, WSL2", "Model-only, Windows", "E2E, WSL2", "E2E, Windows", "E2E − model, WSL2 (ms)", "E2E − model, Windows (ms)"], body)

    print("#### Aynı WSL2 engine'i: D1 (sabah) ve D1b (akşam)\n")
    body = []
    d1rows = [json.loads(x) for x in (RESULTS_DIR / "D1.jsonl").read_text().splitlines()]
    for c in CONFIGS:
        first = runs[c, "wsl2"][0]
        old = [r for r in d1rows if r.get("clock_mode") == "locked" and r["status"] == "valid" and r["lat_model_median_ms"] is not None
               and (f"engine {first['engine']}." in r["note"] if first["engine"] else "_torch-" in r["run_id"])]
        for label, ids in (("D1", [r["run_id"] for r in old]), ("D1b, 1. tur", first["run_ids"])):
            src = {r["run_id"]: r for r in old} | rows
            body.append([CONFIGS[c], label, spread([src[i]["lat_model_median_ms"] for i in ids]), spread([src[i]["lat_model_p95_ms"] for i in ids]),
                         " / ".join(f"{over(i):.1f}" for i in ids), f"`{ids[0][:-1]}1..3`"])
    table(["Yapılandırma", "Ölçüm", "Medyan (ms)", "p95 (ms)", "1,25 katını aşan, r1 / r2 / r3 (%)", "run_id"], body)

    print("#### GPU kayıtları (model-only ve end-to-end bölümleri)\n")
    body = []
    for c in CONFIGS:
        for e in ENVS:
            g = [x for s in runs[c, e] for i in s["run_ids"] for x in gpu(i)]
            col2 = lambda k: [float(x[k]) for x in g]
            core, mem = col2("gr_mhz"), col2("mem_mhz")
            off = sum(abs(x - 2505) > 15 for x in core)
            power = [float(x["power_w"]) for x in g if x["phase"] == "model"]
            limited = sum(int(float(x["event_reasons"])) & ~1 != 0 for x in g)
            body.append([CONFIGS[c], ENVS[e], len(g), f"{min(core):.0f}–{max(core):.0f}", off, f"{min(mem):.0f}–{max(mem):.0f}",
                         f"{np.median(power):.0f}", f"{max(col2('power_w')):.0f}", f"{max(col2('temp_c')):.0f}", limited])
    table(["Yapılandırma", "Ortam", "Örnek", "Core (MHz)", "2505 ± 15 dışı", "Bellek (MHz)", "Güç, model-only medyan (W)", "Güç, en yüksek (W)",
           "Sıcaklık, en yüksek (°C)", "Sınırlama bildiren örnek"], body)

    print("#### Engine'ler ve GPU belleği (1. tekrar)\n")
    d1 = {r["run_id"]: r for r in map(json.loads, (RESULTS_DIR / "D1.jsonl").read_text().splitlines())}
    body = []
    for c in CONFIGS:
        for e in ENVS:
            mems = [m for s in runs[c, e] for i in s["run_ids"] if (m := reported_memory(rows[i])) is not None]
            b = [{**d1, **rows}[s["engine"]] for s in runs[c, e] if s["engine"]]
            body.append([CONFIGS[c], ENVS[e], spread(mems, 0), spread([x["engine_size_mb"] for x in b], 1) if b else "",
                         spread([x["build_time_s"] for x in b], 1) if b else "",
                         "<br>".join(", ".join(f"{k} {n}" for k, n in x["layer_precision_summary"]["layers"].items())
                                     + f", TF32 kernel {x['layer_precision_summary']['tf32_kernels']}" for x in b)])
    table(["Yapılandırma", "Ortam", "GPU belleği (MiB)", "Engine (MiB)", "Build (s)", "Layer'lar, build sırasıyla"], body)

    print("#### Çıktı kontrolü\n")
    body = []
    for p in json.loads((RESULTS_DIR / "D1b_compare.json").read_text())["pairs"]:
        body.append([CONFIGS[p["precision"]], f"{ENVS[p['env']]} / WSL2 ilk build", f"`{p['engine']}`",
                     f"{p['images_with_identical_input']}/{p['images']}", p["non_finite_values"], p["confident_queries"],
                     f"{p['max_confident_logit_diff']:.2g}", f"{p['max_confident_score_diff']:.2g}", f"{p['max_confident_box_diff']:.2g}",
                     f"{p['median_image_box_diff']:.2g}", p["images_with_box_diff_over_0.01"]])
    table(["Yapılandırma", "Karşılaştırma", "Engine", "Aynı girdi", "NaN+inf", "Sorgu ≥ 0,3", "En büyük logit farkı", "En büyük skor farkı",
           "En büyük kutu farkı", "Görüntü başına en büyük kutu farkı, medyan", "Kutu farkı > 0,01 olan görüntü"], body)


if __name__ == "__main__":
    main()
