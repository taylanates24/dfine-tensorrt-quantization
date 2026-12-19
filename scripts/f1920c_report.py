"""Tables of the F1920c report and the gate between its two halves, from results/ only.

  gate      the stop rules: FP16 within 0.1 points of FP32 (else D1's node selection is repeated), TensorRT - ONNX Runtime
            of the INT8 model within 0.5 points, INT8 at most 3 points below FP16; above 1 point a diagnosis is needed.
            Exit code 0: go on, 2: stop rule hit, 3: diagnosis or a new FP16 list first. results/F1920c_gate.json
  accuracy  val2017 mAP at 640 (D1, D2) and 1920x1088 (640-trained weights: D2b; adapted weights: F1920b, F1920c), the INT8
            loss against FP16 of each group
  diagnosis the INT8 loss by part, variants with one part in FP16 (results/F1920c_diag.jsonl)
  paths     mAP with the three pre-processing paths from the same 1920x1080 frame, FP16 and INT8
  builds    mAP of the INT8 builds, and the detection changes on 200 frames between the builds (D2's rule)
  batch2    INT8 engine with batch 2 against batch 1
  latency   latency.py, the new engines beside D2b's in one round (median over builds of the median of the repeats)
  e2e       U2's single stream and 3-slot configuration with the new engines, and the output check
Points are mAP x 100.
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from statistics import median

from common import RESULTS_DIR

PREC = {"fp32": "FP32", "fp16": "FP16", "int8": "INT8 (D2 final)"}
FINAL = "encoder-decoder-noattn-nocoord-entropy-n500"


def jsonl(name):
    path = RESULTS_DIR / name
    return [r for r in (json.loads(x) for x in open(path)) if r.get("status", "valid") == "valid"] if path.exists() else []


def f(v, n=4):
    return "–" if v is None else f"{v:.{n}f}".replace(".", ",")


def last(name, pattern):
    """Newest row with an mAP whose run_id matches."""
    hits = [r for r in jsonl(name) if r.get("map50_95") is not None and re.search(pattern, r["run_id"])]
    return hits[-1] if hits else None


def ort_row(name, suffix):
    hits = [r for r in jsonl(name) if r["onnx"].endswith(suffix)]
    return hits[-1] if hits else None


def new(precision, build=1, batch=1):
    b = f"-bs{batch}" if batch > 1 else ""
    return last("F1920c.jsonl", {"fp32": r"_fp32_tf32-off-1920x1088-f1920-b1_trt-eval_",
                                 "fp16": rf"_fp16_tf32-on-1920x1088-f1920-autocast-b{build}_trt-eval_",
                                 "int8": rf"_int8_tf32-on-f1920-1920x1088-{FINAL}{b}-b{build}_trt-eval_"}[precision])


def best_torch():
    best = json.loads((RESULTS_DIR / "F1920b_best.json").read_text())
    return next(r for r in jsonl("F1920b.jsonl") if r["run_id"] == best["eval_run_id"])


def groups():
    return [
        ("640×640, COCO ağırlıkları (D1, D2)", [
            ("TensorRT FP32", last("D1.jsonl", r"_fp32_tf32-off_trt-eval_")), ("TensorRT FP16", last("D1.jsonl", r"_tf32-on-autocast_trt-eval_")),
            ("TensorRT INT8", last("D2_kademeli.jsonl", rf"tf32-on-{FINAL}-b1_trt-eval_")),
            ("ONNX Runtime INT8", ort_row("D2_kademeli_ort.jsonl", f"_int8_{FINAL}.onnx"))]),
        ("1920×1088, COCO ağırlıkları (D2b)", [
            ("TensorRT FP32", last("D2b.jsonl", r"_fp32_tf32-off-1920x1088-b1_trt-eval_")),
            ("TensorRT FP16", last("D2b.jsonl", r"_tf32-on-1920x1088-autocast-b1_trt-eval_")),
            ("TensorRT INT8", last("D2b.jsonl", rf"tf32-on-1920x1088-{FINAL}-b1_trt-eval_")),
            ("ONNX Runtime INT8", ort_row("D2b_ort.jsonl", f"_int8_1920x1088-{FINAL}.onnx"))]),
        ("1920×1088, uyarlanmış ağırlıklar (F1920)", [
            ("PyTorch FP32", best_torch()), ("TensorRT FP32", new("fp32")), ("TensorRT FP16", new("fp16")), ("TensorRT INT8", new("int8")),
            ("ONNX Runtime INT8", ort_row("F1920c_ort.jsonl", f"_int8_f1920-1920x1088-{FINAL}.onnx"))]),
    ]


def accuracy(_):
    print("| Grup | Çalışma | mAP50-95 | mAP50 | AP small | AP medium | AP large | FP16'ya göre (puan) | Kaynak |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for group, rows in groups():
        ref = dict(rows)["TensorRT FP16"]
        for name, r in rows:
            if r is None:
                print(f"| {group} | {name} | – | – | – | – | – | – | ölçülmedi |")
                continue
            d = "" if name == "TensorRT FP16" or ref is None else f(100 * (r["map50_95"] - ref["map50_95"]), 2)
            print(f"| {group} | {name} | {f(r['map50_95'])} | {f(r['map50'])} | {f(r['ap_small'])} | {f(r['ap_medium'])} | {f(r['ap_large'])} | {d} | "
                  f"`{r.get('run_id') or r['onnx'].split('/')[-1]}` |")
    print("\nINT8'in FP16'ya göre kaybı: " + "; ".join(
        f"{g}: {f(100 * (dict(rs)['TensorRT FP16']['map50_95'] - dict(rs)['TensorRT INT8']['map50_95']), 2)} puan"
        for g, rs in groups() if dict(rs)["TensorRT FP16"] and dict(rs)["TensorRT INT8"]) + ".")


def gate(_):
    rows = dict(groups()[2][1])
    missing = [k for k, v in rows.items() if v is None]
    if missing:
        print("missing:", missing)
        sys.exit(1)
    m = {k: 100 * v["map50_95"] for k, v in rows.items()}
    out = {"points": m, "fp16_minus_fp32": m["TensorRT FP16"] - m["TensorRT FP32"], "trt_int8_minus_ort": m["TensorRT INT8"] - m["ONNX Runtime INT8"],
           "int8_loss_against_fp16": m["TensorRT FP16"] - m["TensorRT INT8"]}
    out["new_fp16_list_needed"] = abs(out["fp16_minus_fp32"]) > 0.1
    out["stop"] = abs(out["trt_int8_minus_ort"]) > 0.5 or out["int8_loss_against_fp16"] > 3
    out["diagnosis_needed"] = not out["stop"] and out["int8_loss_against_fp16"] > 1
    (RESULTS_DIR / "F1920c_gate.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    sys.exit(2 if out["stop"] else 3 if out["diagnosis_needed"] or out["new_fp16_list_needed"] else 0)


def diagnosis(_):
    """The INT8 loss by part: variants of D2 final with one part back in FP16 (scripts/f1920c_diag.py)."""
    ref, full = new("fp16"), new("int8")
    print("| INT8 kalan bölüm | Quantize edilen node | mAP50-95 | FP16'ya göre (puan) | run_id |\n|---|---:|---:|---:|---|")
    tag = lambda n: f"f1920-1920x1088-diag-{n}"
    rec = lambda name: json.loads((RESULTS_DIR / name).read_text())["nodes_selected"]
    rows = [("encoder ve decoder (D2 final)", f"F1920c_quantize_f1920-1920x1088-{FINAL}.json", full)]
    for n, label in (("encoder-only", "yalnızca encoder"), ("decoder-only", "yalnızca decoder"), ("pan-decoder", "encoder'ın PAN yarısı ve decoder")):
        rows.append((label, f"F1920c_diag_quantize_{tag(n)}.json", last("F1920c_diag.jsonl", rf"{tag(n)}-b1_trt-eval_")))
    for label, name, r in rows:
        if r:
            print(f"| {label} | {rec(name)} | {f(r['map50_95'])} | {f(100 * (r['map50_95'] - ref['map50_95']), 2)} | `{r['run_id']}` |")


def paths(_):
    rows = {(r["precision"], r["path"]): r for r in jsonl("F1920c_paths.jsonl")}
    names = {"pil": "PIL (B0)", "opencv": "OpenCV", "gpu": "U1'in fused GPU kernel'i"}
    print("| Precision | Yol, 1920×1080 frame'den | mAP50-95 | mAP50 | AP small | AP medium | AP large | PIL'e göre (puan) | run_id |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for p in ("fp16", "int8"):
        ref = rows.get((p, "pil"))
        for k, n in names.items():
            r = rows.get((p, k))
            if r:
                print(f"| {PREC[p]} | {n} | {f(r['map50_95'])} | {f(r['map50'])} | {f(r['ap_small'])} | {f(r['ap_medium'])} | {f(r['ap_large'])} | "
                      f"{'' if k == 'pil' or not ref else f(100 * (r['map50_95'] - ref['map50_95']), 2)} | `{r['run_id']}` |")


def builds(_):
    print("| INT8 build | mAP50-95 | Build 1'e göre (puan) | run_id |\n|---|---:|---:|---|")
    ref = new("int8")
    for i in (1, 2, 3):
        r = new("int8", i)
        if r:
            print(f"| {i} | {f(r['map50_95'])} | {'' if i == 1 else f(100 * (r['map50_95'] - ref['map50_95']), 2)} | `{r['run_id']}` |")
    print("\n| Precision | Karşılaştırma, 200 frame | Build 1 tespiti (skor ≥ 0,5) | Yeniden bulunan | Fazladan | Bayt bayt aynı frame |\n|---|---|---:|---:|---:|---:|")
    for r in {r["precision"]: r for r in jsonl("F1920c_build_check.jsonl")}.values():
        for i in (2, 3):
            c = r[f"build{i}_against_build1"]
            print(f"| {PREC[r['precision']]} | build {i}, build 1'e karşı | {c['detections_b0']} | {c['found_again']} | {c['new_detections']} | "
                  f"{r[f'build{i}_same_bytes_frames']} |")


def batch2(_):
    one, two = new("int8"), new("int8", 1, 2)
    print("| INT8 engine | mAP50-95 | mAP50 | Batch 1'e göre (puan) | run_id |\n|---|---:|---:|---:|---|")
    for name, r in (("batch 1, build 1", one), ("batch 2, build 1", two)):
        if r:
            print(f"| {name} | {f(r['map50_95'])} | {f(r['map50'])} | {'' if r is one else f(100 * (r['map50_95'] - one['map50_95']), 2)} | `{r['run_id']}` |")


LAT = re.compile(r"(f1920|d2b)-(fp16|int8), build (\d)\. F1920c latency round (\d{8}-\d{6})")


def latency(_):
    rows = [(m, r) for r in jsonl("F1920c.jsonl") if "_trt-latency_" in r["run_id"] and (m := LAT.search(r["note"] or ""))]
    rid = max((m.group(4) for m, _ in rows), default=None)
    d = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for m, r in rows:
        if m.group(4) == rid:
            for k in ("lat_model_median_ms", "lat_model_graph_median_ms", "lat_e2e_median_ms"):
                d[(m.group(1), m.group(2))][k][int(m.group(3))].append(r[k])

    def st(x):
        v = [median(a) for a in x.values()]
        return median(v), min(v), max(v)

    print(f"Tur: {rid}\n\n| Precision | Ağırlıklar | Model-only (ms) [build aralığı] | Graph'lı model-only (ms) [build aralığı] | latency.py end-to-end (ms) | "
          "Model-only, D2b'ye göre | Graph'lı, D2b'ye göre |\n|---|---|---:|---:|---:|---:|---:|")
    for p in ("fp16", "int8"):
        for w, label in (("d2b", "COCO (D2b)"), ("f1920", "uyarlanmış (F1920)")):
            x = d.get((w, p))
            if not x:
                continue
            m, g, e = (st(x[k]) for k in ("lat_model_median_ms", "lat_model_graph_median_ms", "lat_e2e_median_ms"))
            rel = ["", ""]
            if w == "f1920" and (w0 := d.get(("d2b", p))):
                rel = [f"%{f((a[0] / st(w0[k])[0] - 1) * 100, 1)}" for a, k in ((m, "lat_model_median_ms"), (g, "lat_model_graph_median_ms"))]
            print(f"| {PREC[p]} | {label} | {f(m[0], 3)} [{f(m[1], 3)}–{f(m[2], 3)}] | {f(g[0], 3)} [{f(g[1], 3)}–{f(g[2], 3)}] | {f(e[0], 2)} | {rel[0]} | {rel[1]} |")


def e2e(_):
    d = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in jsonl("F1920c_e2e.jsonl"):
        if r["mode"] == "max":
            for k in ("fps", "lat_median_ms", "lat_p99_ms"):
                d[(r["precision"], r["config"])][k][r["build"]].append(r[k])
    print("| Precision | Yapılandırma | Build | En yüksek FPS [build aralığı] | O yükte gecikme medyanı / p99 (ms) |\n|---|---|---:|---:|---:|")
    for (p, c), x in sorted(d.items(), key=lambda kv: (kv[0][0], kv[0][1] != "ref")):
        v = [median(a) for a in x["fps"].values()]
        print(f"| {PREC[p]} | {'tek akış' if c == 'ref' else '3 slot, tek thread'} | {len(v)} | {f(median(v), 1)} [{f(min(v), 1)}–{f(max(v), 1)}] | "
              f"{f(median(median(a) for a in x['lat_median_ms'].values()), 2)} / {f(median(median(a) for a in x['lat_p99_ms'].values()), 2)} |")
    u2 = defaultdict(lambda: defaultdict(list))
    for r in jsonl("U2.jsonl"):
        if r["mode"] == "max" and r["config"] in ("ref", "buf3"):
            u2[(r["precision"], r["config"])][r["build"]].append(r["fps"])
    print("\nKarşılaştırma, U2'nin kendi turu, COCO ağırlıkları (aynı tur değil): " + "; ".join(
        f"{PREC[p]} {'tek akış' if c == 'ref' else '3 slot'} {f(median(median(a) for a in x.values()), 1)} FPS" for (p, c), x in sorted(u2.items())) + ".")
    print("\n| Precision | Yapılandırma | Frame | U1 adım 7 ile bayt bayt aynı | B0 tespiti | Yeniden bulunan | Fazladan |\n|---|---|---:|---:|---:|---:|---:|")
    for r in jsonl("F1920c_e2e_check.jsonl"):
        print(f"| {PREC[r['precision']]} | {r['config']} | {r['frames_returned']} | {r['byte_identical_to_u1_step7']} | {r['detections_b0_vs_b0']} | "
              f"{r['found_again_vs_b0']} | {r['new_detections_vs_b0']} |")


def main():
    tables = {"gate": gate, "accuracy": accuracy, "diagnosis": diagnosis, "paths": paths, "builds": builds, "batch2": batch2, "latency": latency, "e2e": e2e}
    p = argparse.ArgumentParser()
    p.add_argument("table", choices=tables)
    args = p.parse_args()
    tables[args.table](args)


if __name__ == "__main__":
    main()
