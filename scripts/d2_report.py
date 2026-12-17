"""Print the D2 accuracy report tables as Markdown (Turkish headers) from files in results/. No number is typed by hand."""

import json
import re

import numpy as np

from common import RESULTS_DIR

NOISE_POINTS = 0.02  # mAP noise floor in points, set by the project owner
GRID = [(m, n) for m in ("entropy", "max") for n in (128, 300, 500, 1000)]
AP = ("map50_95", "map50", "ap_small", "ap_medium", "ap_large")
FP16 = "D1_dfine-m_fp16_tf32-on-autocast_trt-eval_20261216-085134"
FP32 = "D1_dfine-m_fp32_tf32-off_trt-eval_20261216-084835"


def load(name):
    path = RESULTS_DIR / name
    if not path.exists():
        return []
    rows = map(json.loads, open(path)) if name.endswith(".jsonl") else json.loads(path.read_text())
    return [r for r in rows if r.get("status", "valid") == "valid"] if name.endswith(".jsonl") else rows


def table(title, head, rows):
    print(f"#### {title}\n\n| " + " | ".join(head) + " |")
    print("|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|")
    for r in rows:
        print("| " + " | ".join(map(str, r)) + " |")
    print()


def main():
    rows = load("D2.jsonl")
    d1 = {r["run_id"]: r for r in load("D1.jsonl")}
    layers = {e["run_id"]: e for e in load("D2_layers.json")}
    diag = load("D2_diag.jsonl")
    key = lambda r: (r["calib_method"], r["calib_images"])
    builds = {c: sorted((r for r in rows if key(r) == c and "_trt-build_" in r["run_id"]), key=lambda r: r["run_id"].split("_trt")[0]) for c in GRID}
    evals = {c: next((r for r in rows if key(r) == c and r["map50_95"] is not None), None) for c in GRID}
    quant = {c: load(f"D2_quantize_{c[0]}-n{c[1]}.json") for c in GRID}
    fp16, fp32 = d1[FP16], d1[FP32]
    diff = lambda a, b: f"{100 * (a['map50_95'] - b['map50_95']):+.3f}"
    noise = lambda a, b: "evet" if abs(100 * (a["map50_95"] - b["map50_95"])) < NOISE_POINTS else "hayır"

    out = []
    for c in GRID:
        e, b, q = evals[c], builds[c], quant[c]
        if not (e and b and q):
            out.append([*c, *["eksik"] * 13])
            continue
        s = layers[b[0]["run_id"]]
        out.append([*c, *(f"{e[k]:.4f}" for k in AP), diff(e, fp16), diff(e, fp32), noise(e, fp16),
                    f"{100 * s['int8_any_share']:.1f}% ({100 * s['int8_only_share']:.1f}%)", f"{q['calibration_s']:.0f}",
                    f"{b[0]['build_time_s']:.1f}", f"{b[0]['engine_size_mb']:.1f}", f"`{e['run_id']}`"])
    for label, r in (("FP16 (D1)", fp16), ("FP32, TF32 kapalı (D1)", fp32)):
        out.append([label, "", *(f"{r[k]:.4f}" for k in AP), diff(r, fp16), diff(r, fp32), "", "", "",
                    f"{r['build_time_s']:.1f}", f"{r['engine_size_mb']:.1f}", f"`{r['run_id']}`"])
    table("Ana tablo, TensorRT (build 1)", ["Yöntem", "Görüntü", "mAP50-95", "mAP50", "AP small", "AP medium", "AP large",
          "FP16'ya fark (puan)", "FP32'ye fark (puan)", "Fark 0,02 gürültü tabanının altında mı?",
          "INT8 layer oranı: INT8 içeren (yalnızca INT8)", "Calibration (s)", "Build (s)", "Engine (MiB)", "run_id"], out)

    ort = {re.search(r"int8_(.+)\.onnx", r["onnx"]).group(1): r for r in diag if r["backend"] == "ort"}
    out = []
    for c in GRID:
        r, e = ort.get(f"{c[0]}-n{c[1]}"), evals[c]
        if r and e:
            out.append([*c, *(f"{r[k]:.4f}" for k in AP), diff(r, fp32), f"{e['map50_95']:.4f}", f"{100 * (e['map50_95'] - r['map50_95']):+.2f}"])
    table("Aynı Q/DQ ONNX, ONNX Runtime'da (teşhis, tam val2017)", ["Yöntem", "Görüntü", "mAP50-95", "mAP50", "AP small",
          "AP medium", "AP large", "TRT FP32'ye fark (puan)", "TensorRT mAP50-95", "TensorRT − ONNX Runtime (puan)"], out)

    table("Teşhis koşuları, TensorRT (tam val2017)", ["Etiket", "ONNX", "Çıktı yapılan tensör", "NaN içeren görüntü", "mAP50-95", "mAP50"],
          [[r["label"], "`" + r["onnx"].split("/")[-1] + "`", len(r["exposed"]),
            "/".join(str(v["images_with_nan"]) for v in r["non_finite"].values()) if len(r["exposed"]) < 4
            else sum(v["images_with_nan"] > 0 for v in r["non_finite"].values()),
            f"{r['map50_95']:.4f}", f"{r['map50']:.4f}"] for r in diag if r["backend"] == "trt"])

    for path in sorted(RESULTS_DIR.glob("D2_bisect_*.json")):
        b = json.loads(path.read_text())
        if b.get("status") == "invalid":
            continue
        table(f"İkili arama `{path.name}` ({b['images']} görüntü)", ["Adım", "Çıktı yapılan tensör", "ONNX Runtime tespiti", "Bulunan", "Uyum"],
              [[s["label"], s["exposed"], s["reference_detections"], s["found"], f"{s['share']:.3f}"] for s in b["steps"]])
        print("En küçük yeterli küme:", b.get("smallest_set", "arama bitmedi"), "\n")

    table("Calibration", ["Yöntem", "Görüntü", "Activation Q/DQ çifti", "Weight Q/DQ çifti", "Calibration (s)", "Toplam (s)",
          "En yüksek RAM (MiB)", "Kayıt"],
          [[*c, q["qdq_pairs"]["activation"], q["qdq_pairs"]["weight"], f"{q['calibration_s']:.1f}", f"{q['total_s']:.1f}",
            f"{q['peak_ram_mib']:.0f}", f"`D2_quantize_{c[0]}-n{c[1]}.json`"] for c, q in quant.items() if q])

    out = []
    for c in GRID:
        for i, b in enumerate(builds[c], 1):
            s = layers[b["run_id"]]
            out.append([*c, i, f"{b['engine_size_mb']:.1f}", f"{b['build_time_s']:.1f}", s["kernel_layers"],
                        ", ".join(f"{k} {v}" for k, v in s["classes"].items()), f"{100 * s['int8_any_share']:.1f}%", f"{100 * s['int8_only_share']:.1f}%",
                        f"{s['product_layers_int8']}/{s['product_layers']}",
                        ", ".join(x["node"].replace("/model/", "") + f" ({x['runs_in']})" for x in s["expected_int8_but_other"] + s["expected_int8_not_found"]) or "yok",
                        f"`{b['run_id']}`"])
    table("Engine'ler", ["Yöntem", "Görüntü", "Build", "Boyut (MiB)", "Build (s)", "Kernel layer", "Layer tipleri", "INT8 içeren",
          "Yalnızca INT8", "INT8 çarpım layer'ı", "INT8 beklenip başka kalan", "run_id"], out)

    out = []
    for c in GRID:
        for i, b in enumerate(builds[c], 1):
            m = re.search(r"during the build: (\d+ of \d+)\.", b["note"])
            out.append([*c, i, b["date"][11:19], b["clock_mode"], b["lock_gr_mhz"] or "", m.group(1).replace(" of ", " / ") if m else "örneklenmedi",
                        "evet" if b["clock_mode"] == "locked" else "hayır", f"`{b['run_id']}`"])
    table("Build sırasındaki saat modu", ["Yöntem", "Görüntü", "Build", "Saat", "clock_mode", "Kilit (MHz)",
          "Kilit dışı örnek / örnek", "Latency'de kullanılabilir mi?", "run_id"], out)

    out = []
    for c in GRID:
        r = load(f"D2_compare/compare_D2_int8-{c[0]}-n{c[1]}_vs_fp16-autocast.json")
        if r:
            d = r["max_abs_diff"]["matched_confident"]
            ok = [x for x in r["per_image"] if x["finite"]]
            out.append([*c, r["images"], sum(r["non_finite_values"].values()), r["confident_queries"], f"{d['pred_logits']:.2f}", f"{d['pred_boxes']:.3f}",
                        f"{np.median([x['confident_boxes'] for x in ok]):.3f}", sum(x["confident_boxes"] > 0.01 for x in ok)])
    table("Çıktı kontrolü, FP16 (D1) referansına karşı (eşleşmiş sorgular, skor ≥ 0,3)", ["Yöntem", "Görüntü", "Val görüntüsü", "NaN+inf",
          "Sorgu", "En büyük logit farkı", "En büyük kutu farkı", "Görüntü başına en büyük kutu farkının medyanı",
          "Kutu farkı > 0,01 olan görüntü"], out)

    first = load("D2_first_image_max_scales.json")["activation_scales"]
    ratio = lambda a, b: np.array([a[k] / b[k] for k in first])
    pct = lambda r: " / ".join(f"{x:.2f}" for x in np.percentile(r, [5, 50, 95]))
    out = []
    for n in (128, 300, 500, 1000):
        e, m = quant["entropy", n], quant["max", n]
        if e and m:
            e, m, e0 = e["activation_scales"], m["activation_scales"], quant["entropy", 128]["activation_scales"]
            r = ratio(e, first)
            out.append([n, pct(ratio(m, first)), pct(r), int((r < 0.99).sum()), pct(ratio(e, m)), int((np.abs(ratio(e, e0) - 1) < 0.01).sum()), len(first)])
    table("Activation scale'leri (p5 / medyan / p95)", ["Görüntü", "max / ilk görüntünün max'ı", "entropy / ilk görüntünün max'ı",
          "entropy'nin ilk görüntünün max'ından küçük olduğu tensör", "entropy / max", "entropy-128 ile aynı (±%1) tensör", "Tensör"], out)


if __name__ == "__main__":
    main()
