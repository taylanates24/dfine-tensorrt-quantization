# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""Markdown tables of the D5b report, from results/ only.

  python scripts/d5b_report.py [main|score|attn|gates|latency|builds|derive|pattern|code|all]

  main     recipe x variant: 640x640 mAP in TensorRT (build 1) and ONNX Runtime, loss against FP16, detections with score
           >= 0.5 on the 100 images of the attention check at 1088x1920 (TensorRT build 1 and ONNX Runtime), latency at
           both sizes with and without a CUDA Graph. The recipes' own rows come from D5 (their latency from D5's sessions:
           entropy day, Ultralytics night); the D5b variant measured for latency has the D5b round, with FP16 again
  score    the effect of the score path: mAP with the score path in INT8 (D5) and in float (D5b), and the share of the
           recipe's loss against FP16 it accounts for
  attn     d5_attncheck.py rows of the D5b variants and, for reference, of FP16 and the recipes (CUDA reference)
  gates    d5_attncheck.py map rows of the D5b variants
  latency  every configuration of the D5b latency round, the change against FP16 of the same round
  builds   build rows of the D5b variants: precision summary, size, build time
  derive   results/D5b_derive.json: the score and box paths, their Q/DQ, what each variant took away
  pattern  results/D5b_pattern.json: Ultralytics' exclusion pattern and the wider one, ModelOpt's Q/DQ with each
  code     results/D5b_code.jsonl: the uncommitted files each D5b step ran with
Latency as in d5_report.py: per build the median of its three repeats, then the median over the builds [fastest-slowest].
"""

import json
import sys
from collections import defaultdict

from common import RESULTS_DIR
from d5_report import f, jsonl, ort_evals, evals, pct, span, stats, valid

RECIPES = ("entropy", "ultralytics")
D5B = [f"int8-{r}+score-fp16" for r in RECIPES]
SIZES = ("640x640", "1088x1920")


def d5b_start():
    ts = [p["ts"] for r, p in valid("D5.jsonl") if p["kind"] == "build" and p["config"] in D5B]
    return min(ts) if ts else "99999999-999999"


def d5c_start():
    """First build of a D5c variant: later latency rows belong to the D5c round (d5c_report.py)."""
    ts = [p["ts"] for r, p in valid("D5.jsonl") if p["kind"] == "build" and p["config"].startswith(D5B[1] + "+")]
    return min(ts) if ts else "99999999-999999"


def sessions():
    """(session, size, config) -> latency samples; sessions: d5-day, d5-night (after the first int8-ultralytics build),
    d5b (after the first D5b build), d5c (after the first D5c build)."""
    night = min((p["ts"] for r, p in valid("D5.jsonl") if p["kind"] == "build" and p["config"] == "int8-ultralytics"),
                default="99999999-999999")
    start, after = d5b_start(), d5c_start()
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r, p in valid("D5.jsonl"):
        if p["kind"] != "latency":
            continue
        s = "d5c" if p["ts"] > after else "d5b" if p["ts"] > start else "d5-night" if p["ts"] > night else "d5-day"
        d = out[(s, p["size"], p["config"])]
        d["model"][p["build"]].append(r["lat_model_median_ms"])
        d["e2e"][p["build"]].append(r["lat_e2e_median_ms"])
        if r.get("lat_model_graph_median_ms") is not None:
            d["graph"][p["build"]].append(r["lat_model_graph_median_ms"])
        if r["run_id"].endswith("_r1"):
            d["mem"][p["build"]].append(r["gpu_mem_mb"])
        d["ids"][p["build"]].append(r["run_id"].rsplit("_r", 1)[0])
    return out


def attn_rows():
    """(config, size) -> the newest detection row with the CUDA reference."""
    out = {}
    for r in jsonl("D5_attncheck.jsonl"):
        if r.get("kind") == "detections" and "CUDAExecutionProvider" in r["reference"]:
            out[(r["config"], r["size"])] = r
    return out


def lat_cells(lat, session, config):
    cells = []
    for size in SIZES:
        d, base = lat.get((session, size, config)), lat.get((session, size, "fp16"))
        if not d:
            cells += ["–", "–"]
            continue
        m, g = stats(d["model"]), stats(d["graph"])
        if config == "fp16" or not base:
            cells += [span(m), span(g)]
        else:
            cells += [f"{span(m)} ({pct(m, stats(base['model']))})", f"{span(g)} ({pct(g, stats(base['graph']))})"]
    return cells


def main_table():
    lat, ev, oe, at = sessions(), evals(), ort_evals(), attn_rows()
    best = [s for s in ("d5b",) if any(k[0] == "d5b" and k[2] in D5B for k in lat)]
    head = ["Tarif", "Varyant", "mAP TensorRT (640, b1)", "mAP ONNX Runtime (640)", "FP16'ya göre (puan)",
            "1920 skor ≥ 0,5 tespit: TensorRT / ONNX Runtime", "640 model-only ms", "640 graph ms", "1920 model-only ms", "1920 graph ms",
            "Latency oturumu", "run_id (eval)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    h = ev.get("fp16")
    rows = [("–", "FP16 (AutoCast)", "fp16", "d5b" if best else "d5-day")]
    for r in RECIPES:
        rows += [(r, "tarif (D5)", f"int8-{r}", "d5-day" if r == "entropy" else "d5-night"), (r, "tarif + score-fp16", f"int8-{r}+score-fp16", "d5b")]
    for recipe, name, c, session in rows:
        e, o = ev.get(c), oe.get(c)
        a = at.get((c, "1088x1920"))
        det = f"{a['build1_against_reference']['detections']} / {a['build1_against_reference']['reference_detections']}" if a else "–"
        cells = lat_cells(lat, session, c)
        has_lat = any(x != "–" for x in cells)
        lines.append("| " + " | ".join([recipe, name, f(e["map50_95"], 4) if e else "ölçülmedi", f(o["map50_95"], 4) if o else "–",
                                         f((e["map50_95"] - h["map50_95"]) * 100, 2) if e and h and c != "fp16" else "–", det, *cells,
                                         {"d5-day": "D5 gündüz", "d5-night": "D5 gece", "d5b": "D5b turu"}[session] if has_lat else "ölçülmedi",
                                         f"`{e['run_id']}`" if e else "–"]) + " |")
    return "\n".join(lines)


def score_table():
    ev, oe = evals(), ort_evals()
    h = ev.get("fp16")
    head = ["Tarif", "Motor", "mAP skor yolu INT8 (D5)", "mAP skor yolu float (D5b)", "Fark (puan)", "Tarifin FP16'ya göre kaybı (puan)",
            "Kaybın skor yolundan gelen payı"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in RECIPES:
        for engine, src in (("TensorRT", ev), ("ONNX Runtime", oe)):
            a, b = src.get(f"int8-{r}"), src.get(f"int8-{r}+score-fp16")
            if not a or not b or not h:
                lines.append(f"| {r} | {engine} | " + " | ".join(["ölçülmedi"] * 5) + " |")
                continue
            d, loss = (b["map50_95"] - a["map50_95"]) * 100, (h["map50_95"] - a["map50_95"]) * 100
            lines.append(f"| {r} | {engine} | {f(a['map50_95'], 4)} | {f(b['map50_95'], 4)} | {f(d, 2)} | {f(loss, 2)} | %{f(d / loss * 100, 0)} |")
    return "\n".join(lines)


def attn_table():
    at = attn_rows()
    head = ["Yapılandırma", "Boyut", "Ref. tespit (ONNX Runtime)", "TensorRT tespit", "Bulunan", "Fazladan", "Eşleşmeyen pay",
            "Bulunamayanların nedeni", "Build 2–build 1 payı", "Non-finite", "mha"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for c in ["fp16"] + [x for r in RECIPES for x in (f"int8-{r}", f"int8-{r}+score-fp16")]:
        for s in SIZES:
            r = at.get((c, s))
            if not r:
                continue
            a, b = r["build1_against_reference"], r["build2_against_build1"]
            q = a["not_found_reasons"]
            lines.append(f"| {c} | {s} | {a['reference_detections']} | {a['detections']} | {a['found']} | {a['extra']} | "
                         f"%{f(a['unmatched_share'] * 100, 1)} | skor {q['score']} (<0,5: {q['score_below_0.5']}), sınıf {q['class']}, "
                         f"kutu {q['box']}, yok {q['none']} | %{f(b['unmatched_share'] * 100, 1)} | {sum(r['non_finite'].values())} | "
                         f"{len(r['mha_layers'])} |")
    return "\n".join(lines)


def gates_table():
    head = ["Yapılandırma", "mAP TensorRT", "mAP ONNX Runtime", "Fark (puan)", "mAP FP16", "FP16'dan düşüş (puan)", "Durdu mu"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in jsonl("D5_attncheck.jsonl"):
        if r.get("kind") == "map" and r["config"] in D5B:
            lines.append(f"| {r['config']} | {f(r['map_trt'], 4)} | {f(r['map_ort'], 4)} | {f(r['map_diff'] * 100, 2)} | {f(r['map_fp16'], 4)} | "
                         f"{f(r['map_drop_from_fp16'] * 100, 2)} | {'evet' if r['stop'] else 'hayır'} |")
    return "\n".join(lines)


def latency_table():
    lat = sessions()
    head = ["Boyut", "Yapılandırma", "Model-only ms", "Graph ms", "Uçtan uca ms", "Model-only FP16'ya göre", "Graph FP16'ya göre",
            "Uçtan uca FP16'ya göre", "GPU bellek MB (r1)", "run_id (build 1)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for (s, size, c), d in sorted(lat.items(), key=lambda x: (x[0][1] != "640x640", x[0][2] != "fp16", x[0][2])):
        if s != "d5b":
            continue
        base = lat.get(("d5b", size, "fp16"))
        m, g, t = stats(d["model"]), stats(d["graph"]), stats(d["e2e"])
        rel = ["–"] * 3 if c == "fp16" or not base else [pct(m, stats(base["model"])), pct(g, stats(base["graph"])), pct(t, stats(base["e2e"]))]
        lines.append(f"| {size} | {c} | {span(m)} | {span(g)} | {span(t)} | {' | '.join(rel)} | {span(stats(d['mem']), 0)} | "
                     f"`{d['ids'].get(1, ['–'])[0]}` |")
    return "\n".join(lines)


def repeats_table():
    """Every repeat of the D5b round: model-only, CUDA Graph model-only, end-to-end."""
    start = d5b_start()
    groups = defaultdict(list)
    for r, p in valid("D5.jsonl"):
        if p["kind"] == "latency" and start < p["ts"] < d5c_start():
            groups[(p["size"], p["config"], p["build"])].append(r)
    lines = ["| Boyut | Yapılandırma | Build | Model-only ms r1 / r2 / r3 | Graph ms r1 / r2 / r3 | Uçtan uca ms r1 / r2 / r3 |", "|---|---|---|---|---|---|"]
    for (size, c, b), rs in sorted(groups.items(), key=lambda x: (x[0][0] != "640x640", x[0][1] != "fp16", x[0][2])):
        rs.sort(key=lambda r: r["run_id"])
        col = lambda k: " / ".join(f(r[k]) for r in rs)
        lines.append(f"| {size} | {c} | {b} | {col('lat_model_median_ms')} | {col('lat_model_graph_median_ms')} | {col('lat_e2e_median_ms')} |")
    return "\n".join(lines)


def cost_table():
    """The best D5b variant (D5b round) against its recipe (D5 session of that recipe), with FP16 of both sessions to show
    how far the sessions themselves are apart. Across sessions: an indication, not a same-round comparison."""
    lat = sessions()
    best = sorted({k[2] for k in lat if k[0] == "d5b" and k[2] in D5B})
    lines = ["| Boyut | Ölçü | FP16 D5 oturumu | FP16 D5b turu | Tarif (D5) | Tarif + score-fp16 (D5b) | Tarife göre |", "|---|---|---|---|---|---|---|"]
    for c in best:
        recipe = c.split("+")[0]
        old = "d5-day" if recipe == "int8-entropy" else "d5-night"
        for size in SIZES:
            for k, name in (("model", "model-only ms"), ("graph", "graph ms")):
                g = lambda s, cfg: stats(lat[(s, size, cfg)][k]) if (s, size, cfg) in lat else None
                a, b, h0, h1 = g(old, recipe), g("d5b", c), g(old, "fp16"), g("d5b", "fp16")
                lines.append(f"| {size} | {name} | {f(h0[0]) if h0 else '–'} | {f(h1[0]) if h1 else '–'} | {f(a[0]) if a else '–'} | "
                             f"{f(b[0]) if b else '–'} | {pct(b, a)} |")
    return "\n".join(lines)


def builds_table():
    lines = ["| run_id | Hassasiyet dağılımı (katman) | Engine MiB | Build s | repo_commit |", "|---|---|---|---|---|"]
    for r, p in sorted(valid("D5.jsonl"), key=lambda x: x[0]["run_id"]):
        if p["kind"] == "build" and p["config"] in D5B:
            s = r["layer_precision_summary"] or {}
            lines.append(f"| `{r['run_id']}` | {', '.join(f'{k} {n}' for k, n in s.get('layers', {}).items())} | "
                         f"{f(r['engine_size_mb'], 1)} | {f(r['build_time_s'], 1)} | `{r['repo_commit'][:7]}{'-dirty' if r['repo_commit'].endswith('dirty') else ''}` |")
    return "\n".join(lines)


def derive_table():
    d = json.loads((RESULTS_DIR / "D5b_derive.json").read_text())
    p = d["paths"]["640x640"]
    out = [f"Skor yolu (`{len(p['score'])}` tensör), kaynaklar: " + ", ".join(f"`{x}`" for x in p["score_seeds"]), "",
           "| Tensör | Üreten düğüm | Op |", "|---|---|---|"]
    out += [f"| `{x['tensor']}` | `{x['producer']}` | {x['op']} |" for x in p["score"]]
    out += ["", f"Kutu yolu (`{len(p['box'])}` tensör), kaynaklar: " + ", ".join(f"`{x}`" for x in p["box_seeds"]), "",
            "| Tensör | Üreten düğüm | Op |", "|---|---|---|"]
    out += [f"| `{x['tensor']}` | `{x['producer']}` | {x['op']} |" for x in p["box"]]
    out += ["", f"Ayrım: `{p['split']['node']}` (boyutlar {p['split']['sizes']}); kutu yarısı `{p['split']['box_half']}`, skor yarısı "
            f"`{p['split']['score_half']}`.", "",
            "| Tarif | Boyut | Skor yolunda Q/DQ'lu tensörler | Kutu yolunda Q/DQ'lu tensörler | Varyant | Kaldırılan çift | Kalan Q/DQ (kaynak → türev) | Scale farkı |",
            "|---|---|---|---|---|---|---|---|"]
    for m in d["models"]:
        for v in m["variants"]:
            c = v["checks"]
            out.append(f"| {m['recipe']} | {m['size']} | {', '.join(f'`{t}`' for t in m['score_path_qdq'])} | "
                       f"{', '.join(f'`{t}`' for t in m['box_path_qdq']) or 'yok'} | {v['variant']} | {v['qdq_pairs_removed']} | "
                       f"{c['quantized_tensors_source_derived'][0]} → {c['quantized_tensors_source_derived'][1]} | {c['different_scales_from_source']} |")
    return "\n".join(out)


def pattern_table():
    d = json.loads((RESULTS_DIR / "D5b_pattern.json").read_text())
    out = ["| Desen | Regex | Yakaladığı düğüm | Q/DQ çifti | Head'in çözme kısmında Q/DQ (tensör → okuyan düğüm) | Süre s |", "|---|---|---|---|---|---|"]
    for k, p in d["patterns"].items():
        head = "<br>".join(f"`{t}` → {', '.join(f'`{x}`' for x in r)}" for t, r in p["head_decode_qdq"].items()) or "yok"
        out.append(f"| {k} | `{p['pattern']}` | {p['matched_count']} | {p['qdq_pairs']} | {head} | {f(p['seconds'], 1)} |")
    out += ["", "Yalnız orijinal desende Q/DQ'lu tensörler: " + (", ".join(f"`{t}`" for t in d["only_with_original"]) or "yok"),
            "", "Yalnız geniş desende Q/DQ'lu tensörler: " + (", ".join(f"`{t}`" for t in d["only_with_wide"]) or "yok"),
            "", "Geniş desenin ek yakaladığı düğümler: " + ", ".join(f"`{n}`" for n in d["wide_matches_minus_original"])]
    return "\n".join(out)


def code_table():
    """Consecutive steps that ran with the same uncommitted files, as one row."""
    groups = []
    for r in jsonl("D5b_code.jsonl"):
        state = (r["head"], tuple(sorted(r["uncommitted"].items())))
        if groups and groups[-1][0] == state:
            groups[-1][1].append(r)
        else:
            groups.append((state, [r]))
    lines = ["| Adımlar | İlk adımın tarihi | HEAD | Commit'lenmemiş dosyalar (sha256 ilk 12) |", "|---|---|---|---|"]
    for (head, files), rs in groups:
        steps = rs[0]["step"] if len(rs) == 1 else f"{rs[0]['step']} … {rs[-1]['step']} ({len(rs)} adım)"
        lines.append(f"| {steps} | {rs[0]['date'][:19].replace('T', ' ')} | `{head[:7]}` | "
                     f"{', '.join(f'`{k}` {v[:12]}' for k, v in files)} |")
    return "\n".join(lines)


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    tables = {"main": main_table, "score": score_table, "attn": attn_table, "gates": gates_table, "latency": latency_table, "repeats": repeats_table, "cost": cost_table,
              "builds": builds_table, "derive": derive_table, "pattern": pattern_table, "code": code_table}
    for k, fn in tables.items():
        if what in (k, "all"):
            print(fn() + "\n")


if __name__ == "__main__":
    main()
