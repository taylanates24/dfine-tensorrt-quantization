# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""Markdown tables of the D5c report, from results/ only.

  python scripts/d5c_report.py [blocks|latency|dfine|ultra|heads|all]

  blocks   one row per D5c variant (results/D5c_derive.json, results/D5.jsonl, results/D5_ort.jsonl): nodes made float, Q/DQ
           pairs taken away, 640x640 mAP of build 1 in TensorRT and ONNX Runtime, the change against the base
           (int8-ultralytics+score-fp16, "Ultralytics recipe + score fix"), the share of the base's loss against FP16 it wins
           back, the precision summary and size of the engine
  latency  the D5c latency round: FP16, the base and the variants that win back at least 0.3 points, per size, with the
           speed given up per mAP point won back
  dfine    D-FINE-M next to YOLO26m: where the INT8 loss sits (D1, D2_kademeli rows; D5, D5b, D5c rows)
  ultra    Ultralytics' own export on main without and with the head pattern patch (results/D5c_ultra.jsonl, D5cU.jsonl)
  caps     the score cap against the first calibration image's highest score (D5c_firstimage.json, D5c_caps.json, D5c_capsource.jsonl)
  heads    which nodes the patterns match and which Q/DQ ModelOpt then drops, for every YOLO26 head (results/D5c_heads.json)
Latency as in D5: per build the median of its three repeats, then the median over the builds [fastest-slowest].
"""

import json
import sys
from collections import defaultdict

from common import RESULTS_DIR
from d5_report import f, jsonl, pct, span, stats, valid

BASE = "int8-ultralytics+score-fp16"
ORDER = ["backbone", "c2psa", "neck", "head", "b-p2", "b-p3", "b-p4", "b-p5", "n-td4", "n-td3", "n-bu4", "n-bu5", "h-box", "h-cls",
         "c-attn", "c-rest"]
NAMES = {"backbone": "backbone (model.0-9)", "c2psa": "C2PSA (model.10)", "neck": "neck (model.11-22)", "head": "head (model.23)",
         "b-p2": "backbone P1-P2 (model.0-2)", "b-p3": "backbone P3 (model.3-4)", "b-p4": "backbone P4 (model.5-6)",
         "b-p5": "backbone P5 + SPPF (model.7-9)", "n-td4": "neck top-down P4 (model.11-13)", "n-td3": "neck top-down P3 (model.14-16)",
         "n-bu4": "neck bottom-up P4 (model.17-19)", "n-bu5": "neck bottom-up P5 (model.20-22)", "h-box": "head box branch (one2one_cv2)",
         "h-cls": "head class branch (one2one_cv3)", "c-attn": "C2PSA attention", "c-rest": "C2PSA rest"}
GAIN = 0.003


def cfg(block):
    return f"{BASE}+{block}-fp16"


def evals():
    out = {}
    for r, p in valid("D5.jsonl"):
        if p["kind"] == "eval" and p["size"] == "640x640" and p["build"] == 1:
            out[p["config"]] = r
    return out


def ort():
    out = {}
    for r in jsonl("D5_ort.jsonl"):
        if r.get("status") == "valid" and "_onnxruntime-eval_" in r["run_id"]:
            out[r["run_id"].split("_int8_", 1)[1].split("_onnxruntime-eval_")[0]] = r
    return out


def builds():
    """config -> the build 1 row of its first (single-build) run at 640x640."""
    out = {}
    for r, p in sorted(valid("D5.jsonl"), key=lambda x: x[1]["ts"]):
        if p["kind"] == "build" and p["size"] == "640x640" and p["build"] == 1:
            out.setdefault(p["config"], r)
    return out


def blocks_table():
    d = {(v["block"], v["size"]): v for v in json.loads((RESULTS_DIR / "D5c_derive.json").read_text())["variants"]}
    ev, oe, bu = evals(), ort(), builds()
    h, b = ev["fp16"]["map50_95"], ev[BASE]["map50_95"]
    head = ["Varyant (float blok)", "Float düğüm", "Kaldırılan Q/DQ çifti", "mAP TensorRT", "mAP ONNX Runtime", "Tabana göre (puan)",
            "Kaybın geri kazanılan payı", "Engine MiB", "Hassasiyet dağılımı (katman)", "run_id (eval)"]
    lines = [f"Taban `{BASE}`: TensorRT {f(b, 4)}, FP16 {f(h, 4)}, kayıp {f((h - b) * 100, 2)} puan.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for blk in ORDER:
        v, e = d.get((blk, "640x640")), ev.get(cfg(blk))
        if not v or not e:
            continue
        o, br = oe.get(cfg(blk)), bu.get(cfg(blk))
        s = (br or {}).get("layer_precision_summary") or {}
        lines.append(f"| {NAMES[blk]} | {v['nodes_made_float']} | {v['qdq_pairs_removed']} | {f(e['map50_95'], 4)} | "
                     f"{f(o['map50_95'], 4) if o else '–'} | {f((e['map50_95'] - b) * 100, 2)} | %{f((e['map50_95'] - b) / (h - b) * 100, 0)} | "
                     f"{f(br['engine_size_mb'], 1) if br else '–'} | {', '.join(f'{k} {n}' for k, n in s.get('layers', {}).items())} | `{e['run_id']}` |")
    return "\n".join(lines)


def d5c_start():
    ts = [p["ts"] for r, p in valid("D5.jsonl") if p["kind"] == "build" and p["config"].startswith(BASE + "+")]
    return min(ts) if ts else "99999999-999999"


def latency_table():
    start = d5c_start()
    lat = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r, p in valid("D5.jsonl"):
        if p["kind"] == "latency" and p["ts"] > start:
            d = lat[(p["size"], p["config"])]
            d["model"][p["build"]].append(r["lat_model_median_ms"])
            d["graph"][p["build"]].append(r["lat_model_graph_median_ms"])
            d["e2e"][p["build"]].append(r["lat_e2e_median_ms"])
            d["ids"][p["build"]].append(r["run_id"].rsplit("_r", 1)[0])
    if not lat:
        return "Latency turu yok: hiçbir varyant tabana göre 0,3 puan kazandırmadı ya da tur koşmadı."
    ev = evals()
    head = ["Boyut", "Yapılandırma", "Model-only ms", "Graph ms", "Uçtan uca ms", "Model-only tabana göre", "Graph tabana göre",
            "Graph FP16'ya göre", "mAP puanı başına graph süresi", "run_id (build 1)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for (size, c), d in sorted(lat.items(), key=lambda x: (x[0][0] != "640x640", x[0][1] != "fp16", x[0][1] != BASE, x[0][1])):
        m, g, t = stats(d["model"]), stats(d["graph"]), stats(d["e2e"])
        bm, bg = stats(lat[(size, BASE)]["model"]), stats(lat[(size, BASE)]["graph"])
        hg = stats(lat[(size, "fp16")]["graph"])
        per = "–"
        if c not in ("fp16", BASE) and c in ev and BASE in ev and bg:
            gain = (ev[c]["map50_95"] - ev[BASE]["map50_95"]) * 100
            per = f"%{f((g[0] / bg[0] - 1) * 100 / gain, 1)} / puan" if gain > 0 else "–"
        lines.append(f"| {size} | {c} | {span(m)} | {span(g)} | {span(t)} | {'–' if c in ('fp16', BASE) else pct(m, bm)} | "
                     f"{'–' if c in ('fp16', BASE) else pct(g, bg)} | {'–' if c == 'fp16' else pct(g, hg)} | {per} | `{d['ids'].get(1, ['–'])[0]}` |")
    return "\n".join(lines)


def dfine_table():
    def row(name, pattern):
        rs = [r for x in name for r in jsonl(x) if pattern in r["run_id"] and r.get("status") == "valid" and r.get("map50_95") is not None]
        return rs[-1] if rs else None

    d_fp16 = row(["D1.jsonl"], "D1_dfine-m_fp16_tf32-on-autocast_trt-eval_")
    pairs = [("D-FINE-M", "FP16 (AutoCast)", d_fp16, d_fp16),
             ("D-FINE-M", "yalnızca backbone INT8", row(["D2_kademeli.jsonl"], "-backbone-entropy-n500-b1_trt-eval_"), d_fp16),
             ("D-FINE-M", "tam INT8, attention MatMul'ları FP16, koordinat INT8", row(["D2_kademeli.jsonl"], "-full-noattn-entropy-n500-b1_trt-eval_"), d_fp16),
             ("D-FINE-M", "aynısı, koordinat hesabı FP16", row(["D2_kademeli.jsonl"], "-full-noattn-nocoord-entropy-n500-b1_trt-eval_"), d_fp16),
             ("D-FINE-M", "D2 final: encoder + decoder INT8, backbone, attention ve koordinat FP16",
              row(["D2_kademeli.jsonl"], "-encoder-decoder-noattn-nocoord-entropy-n500-b1_trt-eval_"), d_fp16)]
    ev = evals()
    y = ev.get("fp16")
    pairs += [("YOLO26m", "FP16 (AutoCast)", y, y), ("YOLO26m", "Ultralytics tarifi (D5)", ev.get("int8-ultralytics"), y),
              ("YOLO26m", "Ultralytics tarifi + skor düzeltmesi (D5b)", ev.get(BASE), y)]
    pairs += [("YOLO26m", f"+ {NAMES[b]} float (D5c)", ev.get(cfg(b)), y) for b in ORDER if cfg(b) in ev]
    lines = ["| Model | Yapılandırma | mAP50-95 (640, TensorRT) | FP16'ya göre (puan) | run_id |", "|---|---|---|---|---|"]
    for model, name, r, ref in pairs:
        if not r:
            continue
        lines.append(f"| {model} | {name} | {f(r['map50_95'], 4)} | {'–' if r is ref else f((r['map50_95'] - ref['map50_95']) * 100, 2)} | `{r['run_id']}` |")
    return "\n".join(lines)


def ultra_table():
    rows = jsonl("D5c_ultra.jsonl")
    ours = {r["run_id"].split("_trt-eval_")[0].rsplit("-", 2)[-2]: r for r in jsonl("D5cU.jsonl") if r.get("status") == "valid"}
    lines = ["| Ağaç | Boyut | Adım | Sonuç | Kayıt |", "|---|---|---|---|---|"]
    for r in rows:
        k = r["kind"]
        if k == "export":
            res = f"exit {r['exit']}, {f(r['seconds'] / 60, 1)} dk" + (f", fraction {r['fraction']}" if r.get("fraction") else "")
            src = f"Ultralytics `{r['ultralytics']['commit'][:9]}`, diff: {', '.join(r['ultralytics']['diff_files']) or 'yok'}"
        elif k == "qdq":
            x = [v for n, v in r["onnx_files"].items() if "int8" in n] or list(r["onnx_files"].values())
            res = "; ".join(f"{v['qdq_pairs']} Q/DQ, skor yolunda: {', '.join(t.split('/')[-1] for t in v['score_path_qdq']) or 'yok'}, "
                            f"one2one_cv3'te {v['one2one_cv3_qdq']}" for v in x)
            src = ", ".join(r["onnx_files"])
        elif k == "ultralytics-val":
            res, src = f"mAP50-95 {f(r['map50_95'], 4)}, mAP50 {f(r['map50'], 4)}", "Ultralytics val, coco-val.yaml"
        elif k == "count1920":
            res, src = f"skor ≥ 0,5: {r['detections_score_ge_0_5']} tespit, en yüksek skor {f(r['max_score'], 3)}", r["engine"]
        else:
            continue
        lines.append(f"| {r['tree']} | {r['size']} | {k} | {res} | {src} |")
    for tree, r in sorted(ours.items()):
        lines.append(f"| {tree} | 640 | eval_coco.py (ortak eval) | mAP50-95 {f(r['map50_95'], 4)} | `{r['run_id']}` |")
    return "\n".join(lines)


def heads_table():
    d = json.loads((RESULTS_DIR / "D5c_heads.json").read_text())
    lines = ["| Model | Uçtan uca | Desen eşleşmesi: original / #27775 / dar / geniş | Q/DQ çifti: main / +dar / +geniş | Dar desenin kaldırdığı Q/DQ | Geniş desenin kaldırdığı Q/DQ | Eklenen |",
             "|---|---|---|---|---|---|---|"]
    for r in d["models"]:
        m, q = r["matched"], r.get("qdq_pairs", {})
        show = lambda x: ", ".join(f"`{t.split('/')[-1]}`" for t in x) or "yok"
        lines.append(f"| {r['model']} | {'evet' if r['end_to_end'] else 'hayır'} | {m['original']} / {m['pr27775']} / {m['narrow']} / {m['wide']} | "
                     f"{q.get('main', '–')} / {q.get('main+narrow', '–')} / {q.get('main+wide', '–')} | {show(r.get('main+narrow_qdq_removed', {}))} | "
                     f"{show(r.get('main+wide_qdq_removed', {}))} | {show(r.get('main+narrow_qdq_added', []) + r.get('main+wide_qdq_added', []))} |")
    return "\n".join(lines)


def caps_table():
    first = {(r["source"], r["size"]): r for r in json.loads((RESULTS_DIR / "D5c_firstimage.json").read_text())["rows"]}
    lines = ["| Model | Boyut | Calibration görüntüsü | İlk görüntü | İlk görüntünün en yüksek skoru | Skorların üst sınırı | Oran |", "|---|---|---:|---|---:|---:|---:|"]
    for r in first.values():
        m, c = r["first_image_highest_score"], r["score_cap"]
        lines.append(f"| {r['source']} | {r['size']} | {r['images']} | `{r['first']}` | {f(m, 4)} | {f(c, 4)} | {f(c / m, 4)} |")
    lines += ["", "Aynı 16 görüntü, yalnızca ilk sıradaki değişiyor (D5 tarifi, Ultralytics ana branch'inin `format=engine` grafiği, 1088×1920):", "",
              "| İlk görüntü | Skorların üst sınırı |", "|---|---:|"]
    lines += [f"| `{r.get('first_image', '0000_000000522195.npy')}` | {f(r['score_cap'], 4)} |" for r in jsonl("D5c_capsource.jsonl")]
    lines += ["", "D5 tarifinin sınırı, görüntü sayısına göre (ilk görüntü hep aynı):", "", "| Boyut | Görüntü sayısı → sınır |", "|---|---|"]
    by = defaultdict(list)
    for r in json.loads((RESULTS_DIR / "D5c_caps.json").read_text())["models"]:
        if r["source"].startswith("D5"):
            by[r["size"]].append(f"{r['images']} → {f(r['score_cap'], 3)}")
    return "\n".join(lines + [f"| {k} | {', '.join(v)} |" for k, v in by.items()])


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    tables = {"blocks": blocks_table, "latency": latency_table, "dfine": dfine_table, "ultra": ultra_table, "heads": heads_table, "caps": caps_table}
    for k, fn in tables.items():
        if what in (k, "all"):
            try:
                print(fn() + "\n")
            except FileNotFoundError as e:
                print(f"({k}: {e.filename} yok)\n")


if __name__ == "__main__":
    main()
