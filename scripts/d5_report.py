# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""Markdown tables of the D5 report, from results/ only.

  python scripts/d5_report.py [main|hi|builds|attn|gates|all]

  main    640x640: mAP50-95 of build 1, ONNX Runtime mAP of the Q/DQ model and the difference, the difference to FP16,
          latency.py model-only, model-only with a CUDA Graph and end-to-end median, GPU memory, and the change against FP16
          of the same session
  hi      1088x1920: the same latency columns (no mAP: accuracy is measured at 640x640 only)
  builds  every D5 build row: precision summary of the layer dump, engine size, build time
  attn    d5_attncheck.py detection rows: TensorRT build 1 against ONNX Runtime and build 2 against build 1 on 100 val
          images, the reasons of the unmatched detections, non-finite values, fused mha layers
  gates   d5_attncheck.py map rows: the mAP stop rules
  repeats 640x640 latency per build and repeat: model-only, CUDA Graph model-only, end-to-end (the two-mode repeats)
  heads   the quantized score path of the head and the score cap it sets (results/D5_head_scales.json)
  quant   ModelOpt runs of the INT8 models: time, peak memory, Q/DQ count (results/D5_quantize_*_n500.json)
Latency per build: the median of its three repeats; per configuration the median over the three builds, with the
fastest and slowest build in brackets. GPU memory is repeat 1 of each build (docs/protocol.md). Sessions: "day" is the
round of fp32, fp16 and int8-entropy; "night" the round of fp16 again and int8-ultralytics, every latency row after the
first int8-ultralytics build (Taylan's decision of 2026-12-17: FP16 again in the same session as Ultralytics' INT8).
"""

import json
import re
import sys
from collections import defaultdict
from statistics import median

from common import RESULTS_DIR

TAG = re.compile(r"^D5_yolo26m_(fp32|fp16|int8)_tf32-(on|off)-(640x640|1088x1920)-([a-z0-9+-]+?)-b(\d)_trt-(build|eval|latency)_(\d{8}-\d{6})")
NAMES = {"fp32": "FP32 (TF32 off)", "fp16": "FP16 (AutoCast)", "int8-entropy": "INT8, entropy (D2 settings)",
         "int8-ultralytics": "INT8, Ultralytics recipe", "int8-entropy-attnfp16": "INT8 entropy, attention FP16 (1920 set)",
         "int8-ultralytics-attnfp16": "INT8 Ultralytics, attention FP16 (1920 set)",
         "int8-entropy+score-fp16": "INT8 entropy + score path float (D5b)", "int8-ultralytics+score-fp16": "INT8 Ultralytics + score path float (D5b)"}
ORDER = list(NAMES)


def jsonl(name):
    path = RESULTS_DIR / name
    return [json.loads(x) for x in open(path)] if path.exists() else []


def f(v, n=3):
    return "–" if v is None else f"{v:.{n}f}".replace(".", ",")


def parse(r):
    m = TAG.match(r["run_id"])
    return None if not m else {"precision": m.group(1), "size": m.group(3), "config": m.group(4), "build": int(m.group(5)),
                                "kind": m.group(6), "ts": m.group(7)}


def valid(name):
    for r in jsonl(name):
        p = parse(r)
        if p and r.get("status") == "valid":
            yield r, p


def night_start():
    ts = [p["ts"] for r, p in valid("D5.jsonl") if p["kind"] == "build" and p["config"] == "int8-ultralytics"]
    return min(ts) if ts else "99999999-999999"


def latency():
    """(session, size, config) -> {"model"|"graph"|"e2e"|"mem": build -> [values]}."""
    start = night_start()
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r, p in valid("D5.jsonl"):
        if p["kind"] != "latency":
            continue
        d = out[("night" if p["ts"] > start else "day", p["size"], p["config"])]
        d["model"][p["build"]].append(r["lat_model_median_ms"])
        d["e2e"][p["build"]].append(r["lat_e2e_median_ms"])
        if r.get("lat_model_graph_median_ms") is not None:
            d["graph"][p["build"]].append(r["lat_model_graph_median_ms"])
        if r["run_id"].endswith("_r1"):
            d["mem"][p["build"]].append(r["gpu_mem_mb"])
        d["ids"][p["build"]].append(r["run_id"].rsplit("_r", 1)[0])
    return out


def stats(per_build):
    x = [median(v) for _, v in sorted(per_build.items()) if v]
    return (median(x), min(x), max(x), len(x)) if x else None


def span(s, n=3):
    if not s:
        return "ölçülmedi"
    return f"{f(s[0], n)} [{f(s[1], n)}–{f(s[2], n)}]" + ("" if s[3] == 3 else f" ({s[3]} build)")


def pct(a, b):
    return "–" if not a or not b else f"%{f((a[0] / b[0] - 1) * 100, 1)}"


def evals():
    out = {}
    for r, p in valid("D5.jsonl"):
        if p["kind"] == "eval" and p["build"] == 1 and p["size"] == "640x640":
            out[p["config"]] = r
    return out


def ort_evals():
    out = {}
    for r in jsonl("D5_ort.jsonl"):
        m = re.search(r"_int8_(.+)_onnxruntime-eval_", r["run_id"])
        if m and r.get("status") == "valid":
            out[m.group(1)] = r
    return out


def latency_rows(lat, session, size, configs, with_map):
    head = ["Yapılandırma"]
    if with_map:
        head += ["mAP50-95 (TensorRT b1)", "mAP50-95 (ONNX Runtime)", "Fark (puan)", "FP16'ya göre (puan)"]
    head += ["Model-only medyan ms", "CUDA Graph model-only ms", "Uçtan uca medyan ms", "Model-only FP16'ya göre",
             "Graph FP16'ya göre", "Uçtan uca FP16'ya göre", "GPU bellek MB (r1)", "run_id (eval / latency build 1)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    ev, oe = evals(), ort_evals()
    base = lat.get((session, size, "fp16"), {})
    for c in configs:
        d = lat.get((session, size, c))
        cells = [NAMES[c]]
        if with_map:
            e, o, h = ev.get(c), oe.get(c), ev.get("fp16")
            cells += [f(e["map50_95"], 4) if e else "ölçülmedi", f(o["map50_95"], 4) if o else "–",
                      f((e["map50_95"] - o["map50_95"]) * 100, 2) if e and o else "–",
                      f((e["map50_95"] - h["map50_95"]) * 100, 2) if e and h and c != "fp16" else "–"]
        if d:
            m, g, t = stats(d["model"]), stats(d["graph"]), stats(d["e2e"])
            bm, bg, bt = (stats(base[k]) if base else None for k in ("model", "graph", "e2e"))
            same = c == "fp16"
            cells += [span(m), span(g), span(t), "–" if same else pct(m, bm), "–" if same else pct(g, bg),
                      "–" if same else pct(t, bt), span(stats(d["mem"]), 0)]
            ids = d["ids"].get(1, [None])[0]
        else:
            cells += ["ölçülmedi"] * 3 + ["–"] * 3 + ["ölçülmedi"]
            ids = None
        run_ids = [x for x in ((ev.get(c) or {}).get("run_id") if with_map else None, ids) if x]
        cells.append("<br>".join(f"`{x}`" for x in run_ids) or "–")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main_table():
    lat = latency()
    out = ["**Gündüz oturumu, 640×640, batch 1**", "",
           latency_rows(lat, "day", "640x640", ["fp32", "fp16", "int8-entropy", "int8-entropy-attnfp16"], True), "",
           "**Gece oturumu, 640×640, batch 1** (FP16 aynı oturumda yeniden)", "",
           latency_rows(lat, "night", "640x640", ["fp16", "int8-ultralytics", "int8-ultralytics-attnfp16"], True)]
    return "\n".join(out)


def hi_table():
    lat = latency()
    return "\n".join(["**Gündüz oturumu, 1088×1920, batch 1**", "",
                      latency_rows(lat, "day", "1088x1920", ["fp32", "fp16", "int8-entropy"], False), "",
                      "**Gece oturumu, 1088×1920, batch 1**", "",
                      latency_rows(lat, "night", "1088x1920", ["fp16", "int8-ultralytics"], False)])


def builds_table():
    lines = ["| run_id | Hassasiyet dağılımı (katman) | TF32 kernel | Engine MiB | Build s |", "|---|---|---|---|---|"]
    rows = sorted(valid("D5.jsonl"), key=lambda x: (x[1]["size"], ORDER.index(x[1]["config"]) if x[1]["config"] in ORDER else 99,
                                                    x[1]["build"]))
    for r, p in rows:
        if p["kind"] != "build":
            continue
        s = r["layer_precision_summary"] or {}
        layers = ", ".join(f"{k} {n}" for k, n in s.get("layers", {}).items())
        lines.append(f"| `{r['run_id']}` | {layers} | {s.get('tf32_kernels', '–')} | {f(r['engine_size_mb'], 1)} | {f(r['build_time_s'], 1)} |")
    return "\n".join(lines)


def reasons(x):
    q = x.get("not_found_reasons")
    if not q:
        return "–"
    return f"skor {q['score']} (<0,5: {q['score_below_0.5']}), sınıf {q['class']}, kutu {q['box']}, yok {q['none']}"


def attn_table():
    head = ["Yapılandırma", "Boyut", "Referans", "Ref. tespit", "Bulunan", "Fazladan", "Eşleşmeyen pay", "Bulunamayanların nedeni",
            "Fazladanların nedeni", "Build 2–build 1 payı", "Non-finite", "mha katmanı", "Tarih"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in jsonl("D5_attncheck.jsonl"):
        if r.get("kind") != "detections":
            continue
        a, b = r["build1_against_reference"], r["build2_against_build1"]
        ref = "CUDA" if "CUDAExecutionProvider" in r["reference"] else "CPU"
        ex = a.get("extra_reasons")
        exs = "–" if not ex else f"skor {ex['score']} (<0,5: {ex['score_below_0.5']}), sınıf {ex['class']}, kutu {ex['box']}, yok {ex['none']}"
        nf = sum(r["non_finite"].values())
        mha = sorted({k["tactic"] or k["name"] for k in r["mha_layers"]})
        lines.append(f"| {r['config']} | {r['size']} | ONNX Runtime {ref} | {a['reference_detections']} | {a['found']} | {a['extra']} | "
                     f"%{f(a['unmatched_share'] * 100, 1)} | {reasons(a)} | {exs} | %{f(b['unmatched_share'] * 100, 1)} | {nf} | "
                     f"{len(r['mha_layers'])}{': ' + ', '.join(mha) if mha else ''} | {r['date'][:16].replace('T', ' ')} |")
    return "\n".join(lines)


def gates_table():
    head = ["Yapılandırma", "mAP TensorRT", "mAP ONNX Runtime", "Fark (puan)", "mAP FP16", "FP16'dan düşüş (puan)", "Durdu mu", "run_id'ler"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in jsonl("D5_attncheck.jsonl"):
        if r.get("kind") != "map" or "map_fp16" not in r:
            continue
        lines.append(f"| {r['config']} | {f(r['map_trt'], 4)} | {f(r['map_ort'], 4)} | {f(r['map_diff'] * 100, 2)} | {f(r['map_fp16'], 4)} | "
                     f"{f(r['map_drop_from_fp16'] * 100, 2)} | {'evet' if r['stop'] else 'hayır'} | "
                     f"`{r['trt_run_id']}`<br>`{r['ort_run_id']}`<br>`{r['fp16_run_id']}` |")
    return "\n".join(lines)


def repeats_table():
    start = night_start()
    lines = ["| Oturum | Yapılandırma | Build | Model-only ms r1 / r2 / r3 | Graph ms r1 / r2 / r3 | Uçtan uca ms r1 / r2 / r3 | run_id |",
             "|---|---|---|---|---|---|---|"]
    groups = defaultdict(list)
    for r, p in valid("D5.jsonl"):
        if p["kind"] == "latency" and p["size"] == "640x640":
            groups[("gece" if p["ts"] > start else "gündüz", p["config"], p["build"])].append(r)
    for (sess, c, b), rs in sorted(groups.items(), key=lambda x: (x[0][0] != "gündüz", ORDER.index(x[0][1]), x[0][2])):
        rs.sort(key=lambda r: r["run_id"])
        col = lambda k: " / ".join(f(r[k]) for r in rs)
        lines.append(f"| {sess} | {c} | {b} | {col('lat_model_median_ms')} | {col('lat_model_graph_median_ms')} | {col('lat_e2e_median_ms')} | "
                     f"`{rs[0]['run_id'].rsplit('_r', 1)[0]}` |")
    return "\n".join(lines)


def heads_table():
    d = json.loads((RESULTS_DIR / "D5_head_scales.json").read_text())
    lines = ["| Yapılandırma | Boyut | Q/DQ'lu skor tensörleri (model.23) | Scale | Zero point | En büyük skor |", "|---|---|---|---|---|---|"]
    for m in d["models"]:
        q = m["score_path_q"]
        scales = sorted({x["scale"] for x in q})
        lines.append(f"| {m['config']} | {m['size']} | {', '.join(x['tensor'].split('/')[-1] for x in q)} | "
                     f"{', '.join(f(x, 6) for x in scales)} | {', '.join(sorted({str(x['zero_point']) for x in q}))} | {f(m['score_cap'], 4)} |")
    return "\n".join(lines)


def quant_table():
    lines = ["| Dosya | Tarif | Boyut | Süre dk | Tepe RAM GiB | Q/DQ çifti | Q/DQ'suz quantize edilebilir düğüm |", "|---|---|---|---|---|---|---|"]
    for path in sorted(RESULTS_DIR.glob("D5_quantize_*_n500.json")):
        d = json.loads(path.read_text())
        lines.append(f"| `{path.name}` | {d['variant']} | {d['size']} | {f(d['seconds'] / 60, 1)} | {f(d['peak_rss_gib'], 1)} | "
                     f"{d['QuantizeLinear']} | {d['quantizable_type_nodes_without_qdq']} |")
    return "\n".join(lines)


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    tables = {"main": main_table, "hi": hi_table, "builds": builds_table, "attn": attn_table, "gates": gates_table,
              "repeats": repeats_table, "heads": heads_table, "quant": quant_table}
    for k, fn in tables.items():
        if what in (k, "all"):
            print(fn() + "\n")


if __name__ == "__main__":
    main()
