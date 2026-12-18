# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""Tables of reports/D5_hazirlik_<date>.md from results/D5_export.json, D5_exclusions.json, D5_calib.json, D5_fp16.json
D5_quantize_ultralytics_*.json (timing trials) and D5_derive_*.json. Prints Markdown.
The plan table comes from scripts/d5_plan.py.

  python scripts/d5_prep_report.py
"""

import json

from common import RESULTS_DIR


def num(x, d=4):
    return "-" if x is None else f"{x:.{d}g}".replace(".", ",")


def main():
    e = json.loads((RESULTS_DIR / "D5_export.json").read_text())
    print("| Girdi | Dosya | Boyut (MB) | Opset | Node | Girdi | Çıktı | ORT-PyTorch kutu farkı, güvenli (px) | ORT-PyTorch skor farkı, güvenli | "
          "Eşi bulunmayan güvenli tespit | Sıra bazında kutu farkı (px) | Sıra bazında skor farkı |")
    print("|---|---|---:|---|---:|---|---|---:|---:|---:|---:|---:|")
    for size, i in e["sizes"].items():
        c = i["onnxruntime_cpu_vs_pytorch_cpu"]
        m = c["max_abs_diff"]
        inp = ", ".join(f"`{k}` {v['shape']} {v['dtype']}" for k, v in i["inputs"].items())
        out = ", ".join(f"`{k}` {v['shape']} {v['dtype']}" for k, v in i["outputs"].items())
        print(f"| {size} | `{i['file']}` | {num(i['bytes'] / 2**20, 3)} | {i['opset']['ai.onnx']} | {i['nodes']} | {inp} | {out} | "
              f"{num(m['confident_box_px'])} | {num(m['confident_score'])} | {c['confident_unmatched_total']} | "
              f"{num(m['by_index_box_px'])} | {num(m['by_index_score'])} |")
    print(f"\nKarşılaştırma: {e['sizes'][next(iter(e['sizes']))]['onnxruntime_cpu_vs_pytorch_cpu']['images']} val2017 görüntüsü (seed 0 listesi), "
          "güvenli = PyTorch skoru en az 0,3, aynı sınıftaki en yakın ONNX Runtime kutusuyla eşlenmiş. "
          f"İki boyutta node adları aynı: {e.get('same_node_names_in_both_sizes')}. "
          f"Sürümler: Ultralytics {e['ultralytics']}, torch {e['torch']}, onnx {e['onnx']}, onnxruntime {e['onnxruntime']} (CPU).\n")

    x = json.loads((RESULTS_DIR / "D5_exclusions.json").read_text())
    for size, i in x["sizes"].items():
        print(f"**{size}:** desen `{i['pattern_on_ultralytics_graph']}`, Ultralytics'in grafiği {i['ultralytics_graph']['nodes']} node "
              f"(opset {i['ultralytics_graph']['opset']['ai.onnx']}, onnxslim), bizimki {i['our_graph_nodes']} node. "
              f"Hariç tutulan: Ultralytics'te {len(i['excluded_in_ultralytics_graph'])}, bizde {len(i['excluded_in_our_graph'])}, "
              f"adla eşlenen {len(i['mapped_by_name'])}, eşlenemeyen {len(i['not_mapped'])}, yalnız bizde {len(i['only_in_our_exclusion'])}. "
              f"d5_yolo.py'deki kopya aynı deseni veriyor: {i['copy_in_d5_yolo_same_pattern']}.\n")
    first = next(iter(x["sizes"].values()))
    print("| Node (iki boyutta aynı) | Op | Bizim grafikte |")
    print("|---|---|---|")
    for n in first["excluded_in_ultralytics_graph"]:
        print(f"| `{n['node']}` | {n['op_type']} | {'var' if n['node'] in first['mapped_by_name'] else 'yok'} |")

    c = json.loads((RESULTS_DIR / "D5_calib.json").read_text())
    print(f"\n### Calibration verisi\n\n{c['split']}, seed {c['seed']}, {c['images']} görüntü, liste sha256 `{c['list_sha256'][:12]}…`, "
          f"D2'nin listesiyle aynı: {c['same_list_as_D2']}.\n")
    print("| Klasör | Dosya | Şekil |")
    print("|---|---:|---|")
    for d in c["dirs"].values():
        print(f"| `{d['dir']}` | {d['files']} | {d['shape']} |")
    print(f"| `{c['autocast_dir']['dir']}` (AutoCast) | {c['autocast_dir']['files']} | |")

    f = json.loads((RESULTS_DIR / "D5_fp16.json").read_text())
    a, b = f["640x640"], f["1088x1920"]
    print(f"\n### FP16 ONNX\n\n**640x640:** `{a['method']}`, ayarlar {json.dumps(a['settings'])}, {a['calibration']['images']} görüntü, "
          f"{num(a['seconds'], 3)} s. Node: {a['nodes_total']}, FP16 {a['nodes_fp16']}, FP32 {a['nodes_fp32']}, çıktıdaki Cast {a['casts_in_output']}. "
          f"FP32 kalma nedeni: {', '.join(f'{k} ({v})' for k, v in a['fp32_by_reason'].items())}. "
          f"Op türüne göre: {', '.join(f'{k} {v}' for k, v in a['fp32_by_op_type'].items())}.\n")
    print(f"**1088x1920:** {b['method']}. Listede olup bu grafikte bulunmayan ad: {len(b['names_not_in_this_graph'])}.\n")

    trials = sorted((json.loads(p.read_text()) for p in RESULTS_DIR.glob("D5_quantize_ultralytics_*_n*.json")),
                    key=lambda r: (r["size"], r["calibration"]["images"]))
    print("### Ultralytics tarifi, CPU calibration deneme koşuları\n")
    print("| Boyut | Görüntü | Süre (s) | Tepe RAM (GiB) | QuantizeLinear | Q/DQ'suz quantize edilebilir node | Dosya |")
    print("|---|---:|---:|---:|---:|---:|---|")
    for r in trials:
        if not r["timing_trial"]:
            continue
        rss = "kaydedilmedi" if r.get("peak_rss_gib") is None else num(r["peak_rss_gib"], 3)
        print(f"| {r['size']} | {r['calibration']['images']} | {num(r['seconds'], 4)} | {rss} | {r['QuantizeLinear']} | "
              f"{r['quantizable_type_nodes_without_qdq']} | `{r['output']}` |")
    by = {}
    for r in trials:
        by.setdefault(r["size"], set(r["nodes_without_qdq"]))
    if len(by) == 2:
        small, big = by.get("640x640", set()), by.get("1088x1920", set())
        print(f"\nYalnız 1088x1920'de Q/DQ'suz: {', '.join(f'`{n}`' for n in sorted(big - small)) or 'yok'}. "
              f"Yalnız 640x640'ta: {', '.join(f'`{n}`' for n in sorted(small - big)) or 'yok'}.")

    derived = sorted(RESULTS_DIR.glob("D5_derive_*_n*.json"))
    if derived:
        print("\n### 1088x1920 yapılandırması 640x640'ta (`d5_derive.py`)\n")
        print("| Kayıt | Kaynak model | Node listesi | Q/DQ'su kaldırılan node | Kaldırılan Q/DQ çifti | QuantizeLinear: 640 / türetilen / 1920 | "
              "Q/DQ'suz node'lar 1920'yle aynı | Quantize edilen tensörler 1920'yle aynı | 640'tan farklı scale |")
        print("|---|---|---|---|---:|---|---|---|---:|")
        for f in derived:
            d = json.loads(f.read_text())
            c = d["checks"]
            print(f"| `{f.name}` | `{d['derived_from']}` | `{d['node_list_from']}` | {', '.join(f'`{n}`' for n in d['stripped_nodes'])} | "
                  f"{d['qdq_pairs_removed']} | {' / '.join(map(str, c['quantized_tensors_640_derived_1920']))} | {c['nodes_without_qdq_equal_1920']} | "
                  f"{c['quantized_tensors_equal_1920']} | {c['different_scales_from_640']} |")


if __name__ == "__main__":
    main()
