# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""Every number for the LinkedIn carousel, with its source, from results/ only: docs/linkedin/sources.json and sources.md.

  python scripts/linkedin_sources.py [--check]      (main environment, no GPU)

Values are written as they come out of the result rows, not rounded. A latency or FPS value is the median over three
engine builds of the median of three repeats, as in the phase reports; "low" and "high" are the fastest and slowest
build. "derived" marks a value calculated here from other rows, with the formula. Nothing is drawn; "charts" holds the
values to plot. --check exits with 1 if the files differ from what results/ gives now.
"""

import argparse
import json
import sys
from collections import Counter
from statistics import median

import d2yan_report
import d5_report
import d5b_report
import d5c_report
import release_data as data
import u1_report
import u2_report
from common import RESULTS_DIR, ROOT

OUT = ROOT / "docs" / "linkedin"
E = []


def add(group, key, value, unit, what, source, **kw):
    if isinstance(value, tuple):
        kw.update(low=value[1], high=value[2])
        value = value[0]
    E.append({"id": f"{group}.{key}", "group": group, "value": value, "unit": unit, "what": what, **kw, "source": source})
    return value


def ids(name, test):
    return sorted(r["run_id"] for r in data.jsonl(name) if r.get("status") == "valid" and r.get("run_id") and test(r))


def waterfall():
    g = "1_end_to_end"
    r1, rf = u1_report.rounds()[-1], u1_report.extra_round("fused")
    r2 = u2_report.rounds()[-1]
    lat, stages = u1_report.collect(r1)
    d2, _ = u2_report.collect(r2)
    base = "D-FINE-M, 1920x1080 decoded RGB frame in host memory to boxes in host memory, network input 1920x1088, batch 1"
    bars = {}
    for p in ("int8", "fp16"):
        prev = None
        bars[p] = []
        for i, (s, name) in enumerate(data.U1_STEPS.items()):
            rnd = rf if s == "fused" else r1
            src = {"report": "reports/U1_2026-12-18.md, 2.1", "run_ids": ids("U1.jsonl", lambda r: r["step"] == s and r["precision"] == p and r["round"] == rnd and r["kind"] == "latency")}
            kw = dict(precision=p, cuda_graph=s in ("graph", "fused"), measured="end-to-end", step=i)
            fps = add(g, f"{p}.{i}_{s}.fps", u1_report.stats(lat[(s, p)]["fps"]), "FPS", f"{base}. After step {i}: {name}", src, **kw)
            add(g, f"{p}.{i}_{s}.latency", u1_report.stats(lat[(s, p)]["lat_median_ms"]), "ms", f"{base}. Latency of one frame after step {i}: {name}", src, **kw)
            bars[p].append({"label": name, "kind": "total" if prev is None else "step", "start": 0 if prev is None else prev, "end": fps})
            prev = fps
        bars[p].append({"label": "one frame at a time (total after the last step)", "kind": "total", "start": 0, "end": prev})
        st = stages[("b0", p)]
        add(g, f"{p}.b0_preprocessing", median(r["stages_wall_ms"]["pre_cpu"]["median"] for r in st), "ms",
            f"{base}. CPU pre-processing of step 0 (PIL resize, to tensor, float / 255), from the separate stage measurement, not from the latency runs",
            {"report": "reports/U1_2026-12-18.md, 2.1", "run_ids": sorted(r["run_id"] for r in st)}, precision=p, cuda_graph=False, measured="stage of the end-to-end path")
        for c, name in (("ref", "one frame at a time, the last U1 step measured again in U2's round"), ("buf2", "2 frames in flight, one thread"), ("buf3", "3 frames in flight, one thread")):
            x = d2[(c, p, "max")]
            src = {"report": "reports/U2_2026-12-18.md, 2.1", "run_ids": ids("U2.jsonl", lambda r: r["config"] == c and r["precision"] == p and r["round"] == r2 and r["mode"] == "max")}
            kw = dict(precision=p, cuda_graph=True, measured="end-to-end")
            add(g, f"{p}.u2_{c}.fps", u2_report.stats(x["fps"]), "FPS", f"{base}. Highest throughput, frames always available: {name}", src, **kw)
            add(g, f"{p}.u2_{c}.latency", u2_report.stats(x["lat_median_ms"]), "ms", f"{base}. Latency of one frame at that load: {name}", src, **kw)
        ref, best = (u2_report.stats(d2[(c, p, "max")]["fps"])[0] for c in ("ref", "buf3"))
        bars[p] += [{"label": "3 frames in flight, gain inside U2's own round", "kind": "step", "start": ref, "end": best},
                    {"label": "3 frames in flight (total)", "kind": "total", "start": 0, "end": best}]
        ms, fps = u2_report.gpu_limit(p)
        src = {"report": "reports/U2_2026-12-18.md, 2.2", "run_ids": ids("U1.jsonl", lambda r: r["step"] == "fused" and r["precision"] == p and r["kind"] == "stages")}
        add(g, f"{p}.gpu_time_frame_graph", ms, "ms", f"{base}. GPU time of one replay of the whole frame graph (pre-processing, engine, post-processing), CUDA events", src, precision=p, cuda_graph=True, measured="GPU time")
        add(g, f"{p}.gpu_ceiling_frame_graph", fps, "FPS", "Ceiling if the GPU ran only that frame graph back to back", src, precision=p, cuda_graph=True, derived="1000 / GPU time of the frame graph")
        x = d2yan_report.latency(d2yan_report.latest_round())[("trt11", {"int8": "d2final", "fp16": "fp16"}[p], 1920)]
        m = d2yan_report.stats(x["graph"])[0]
        add(g, f"{p}.gpu_ceiling_engine_only", 1000 / m, "FPS", "Ceiling of the engine alone at 1920x1088, batch 1, without pre- and post-processing, as a CUDA Graph",
            {"report": "reports/D2yan_2026-12-17.md, 2", "run_ids": list(x["build_ids"].values()), "file": "results/D2yan_graph.jsonl"}, precision=p, cuda_graph=True, derived=f"1000 / model-only latency with a CUDA Graph ({m} ms)")
    return bars


def graph():
    g, rnd = "2_cuda_graph", d2yan_report.latest_round()
    lat = d2yan_report.latency(rnd)
    chart = []
    for size in (640, 1920):
        v = {}
        for c, p in (("fp16", "fp16"), ("d2final", "int8")):
            x = lat[("trt11", c, size)]
            for mode, k in (("plain", False), ("graph", True)):
                v[(p, k)] = add(g, f"{size}.{p}.{mode}", d2yan_report.stats(x["model" if mode == "plain" else "graph"]), "ms",
                                f"D-FINE-M, {'640x640' if size == 640 else '1920x1088'}, batch 1, {p.upper()}{' (D2 final)' if p == 'int8' else ''}, model-only latency",
                                {"report": "reports/D2yan_2026-12-17.md, 2", "round": rnd, "file": "results/D2yan_graph.jsonl" if k else "results/D2yan.jsonl", "run_ids": list(x["build_ids"].values())},
                                precision=p, cuda_graph=k, measured="model-only", input=size)
        for k in (False, True):
            gain = add(g, f"{size}.int8_gain.{'graph' if k else 'plain'}", (v[("int8", k)] / v[("fp16", k)] - 1) * 100, "%",
                       f"D-FINE-M at {size}, batch 1: INT8 against FP16, model-only, same round", {"report": "reports/D2yan_2026-12-17.md, 2", "round": rnd},
                       cuda_graph=k, measured="model-only", input=size, derived="(INT8 / FP16 - 1) x 100")
            chart.append({"input": size, "cuda_graph": k, "fp16_ms": v[("fp16", k)], "int8_ms": v[("int8", k)], "int8_vs_fp16_pct": gain})
    return chart


def dfine():
    g = "3_dfine_accuracy"
    rows = [("fp32", "TensorRT FP32", "D1.jsonl", "fp32_tf32-off_trt-eval", "reports/D1_2026-12-16.md"),
            ("fp16", "TensorRT FP16 (AutoCast)", "D1.jsonl", "fp16_tf32-on-autocast_trt-eval", "reports/D1_2026-12-16.md"),
            ("int8_d2final", "INT8, D2 final: encoder and decoder INT8; backbone, attention MatMuls and box arithmetic FP16", "D2_kademeli.jsonl", f"on-{data.D2_FINAL}-b1_trt-eval", "reports/D2_2026-12-17.md"),
            ("int8_backbone_only", "only the backbone INT8", "D2_kademeli.jsonl", "on-backbone-entropy-n500-b1_trt-eval", "reports/D5c_2026-12-19.md, 2"),
            ("int8_full_coord_int8", "everything INT8 except the attention MatMuls, box arithmetic INT8", "D2_kademeli.jsonl", "on-full-noattn-entropy-n500-b1_trt-eval", "reports/D5c_2026-12-19.md, 2"),
            ("int8_full_coord_fp16", "everything INT8 except the attention MatMuls, box arithmetic FP16", "D2_kademeli.jsonl", "on-full-noattn-nocoord-entropy-n500-b1_trt-eval", "reports/D5c_2026-12-19.md, 2")]
    chart, ref = [], None
    for key, what, f, pattern, report in rows:
        r = data.newest(f, pattern)
        src = {"report": report, "run_ids": [r["run_id"]]}
        add(g, key, r["map50_95"], "mAP50-95", f"D-FINE-M, 640x640, COCO val2017 (5000 images), {what}", src, input=640, precision=r["precision"])
        ref = r["map50_95"] if key == "fp16" else ref
        if key.startswith("int8"):
            add(g, f"{key}.loss", (r["map50_95"] - ref) * 100, "points", f"{what}: change against FP16", src, derived="(mAP - mAP of FP16) x 100")
        chart.append({"label": what, "map": r["map50_95"]})
    engines = {}
    for f in ("D2_reformat.json", "D4_reformat.json"):
        for e in json.loads((RESULTS_DIR / f).read_text()):
            engines[e["engine"]] = (f, e)
    pick = lambda test: [(f, e) for n, (f, e) in engines.items() if test(n)]
    fp16 = [f"engines/{n}" for n in d2_fp16()]
    sets = [("fp16", "FP16 engine", lambda n: n in fp16, "reports/D2_2026-12-17.md, 2.5"),
            ("backbone_int8", "whole backbone INT8", lambda n: "_tf32-on-backbone-entropy-n500-b" in n, "reports/D2_2026-12-17.md, 2.5"),
            ("d2final", "D2 final, backbone FP16", lambda n: n.startswith(f"engines/D2_kademeli_dfine-m_int8_tf32-on-{data.D2_FINAL}-b"), "reports/D2_2026-12-17.md, 2.5"),
            ("backbone_dsagg_int8", "D2 final plus only the backbone's downsample and aggregation convolutions INT8", lambda n: f"_tf32-on-bb-dsagg-{data.D2_FINAL}-b" in n, "reports/D4_2026-12-17.md, 5")]
    for key, what, test, report in sets:
        es = pick(test)
        src = {"report": report, "file": sorted({f for f, _ in es}), "engines": [e["engine"] for _, e in es]}
        back = lambda e: [x for x in e["reformats"] if x["block"] == "backbone"]
        how = f"median over {len(es)} build(s), layer dump and IProfiler times"
        add(g, f"reformat.{key}.quantize_in_backbone", median(sum(x["kind"] == "quantize" for x in back(e)) for _, e in es), "layers", f"{what}: FP16-to-INT8 reformat layers inside the backbone, 640x640, batch 1 ({how})", src, input=640)
        add(g, f"reformat.{key}.all_in_backbone", median(len(back(e)) for _, e in es), "layers", f"{what}: all reformat layers inside the backbone ({how})", src, input=640)
        add(g, f"reformat.{key}.ms_in_backbone", median(sum(x["ms"] or 0 for x in back(e)) for _, e in es), "ms", f"{what}: time of those reformat layers ({how})", src, input=640)
    return chart


def d2_fp16():
    from d2_kademeli import fp16_engines
    return [e.removeprefix("engines/") for e in fp16_engines()]


def regression():
    g, attn = "4_tensorrt_regression", "encoder-decoder-nocoord-entropy-n500"
    rep = "reports/D2yan_2026-12-17.md, 2"
    for key, pattern, v in (("trt_11_5", f"int8_tf32-on-{attn}-b1_trt-eval", "11.5.0.63"), ("trt_10_16", f"trt10-{attn}-b1_trt-eval", "10.16.1.11")):
        r = data.newest("D2yan.jsonl", pattern)
        add(g, key, r["map50_95"], "mAP50-95", f"D-FINE-M, 640x640, attention MatMuls INT8, TensorRT {v}", {"report": rep, "run_ids": [r["run_id"]]}, input=640, precision="int8")
    r = data.newest("D2yan_ort.jsonl", f"int8_{attn}\\.onnx")
    add(g, "onnxruntime", r["map50_95"], "mAP50-95", "the same Q/DQ model in ONNX Runtime (CUDA provider)", {"report": rep, "file": "results/D2yan_ort.jsonl", "onnx": r["onnx"]}, input=640, precision="int8")
    sha = {}
    for r in data.jsonl("D2yan.jsonl"):
        if "_trt-build_" in r["run_id"] and f"{attn}-b" in r["run_id"] and "1920x1088" not in r["run_id"] and r["status"] == "valid":
            sha[r["run_id"]] = r["note"].split(" sha256 ")[1].split(".")[0]
    add(g, "same_onnx", len(set(sha.values())) == 1, "yes/no", f"Both TensorRT versions built the same ONNX file (sha256 {', '.join(sorted(set(sha.values())))})", {"report": rep, "run_ids": sorted(sha)})
    for label, v in (("trt11-v2", "trt_11_5"), ("trt10", "trt_10_16")):
        r = next(r for r in data.jsonl("NV_mha_runs.jsonl") if r["label"] == label and r["condition"] == "base" and r["status"] == "valid" and r["onnx_nodes"] == 23)
        src = {"report": "reports/NV_mha_repro_2026-12-17.md, 2", "file": "results/NV_mha_runs.jsonl", "row": f"label {label}, condition base"}
        what = f"23-node INT8 attention with random weights (400 tokens, 8 heads of 32, batch 1), TensorRT {r['tensorrt']}"
        add(g, f"repro.{v}.error_vs_numpy", [b["error_vs_numpy"] for b in r["builds"]], "relative error, one value per build", f"{what}: against NumPy", src, precision="int8")
        add(g, f"repro.{v}.error_vs_onnxruntime", [b["error_vs_onnxruntime"] for b in r["builds"]], "relative error, one value per build", f"{what}: against ONNX Runtime", src, precision="int8")
        add(g, f"repro.{v}.wrong_builds", r["wrong_builds"], "builds", f"{what}: builds with a wrong result", src)
        add(g, f"repro.{v}.builds", len(r["builds"]), "builds", f"{what}: builds made", src)


def yolo():
    g = "5a_yolo26_own_pipeline"
    note = "YOLO26m, NMS-free head, this repository's models and calibration list, not an engine exported by Ultralytics"
    chart, first = [], []
    for rows, size in ((data.ladder(), "640x640"), (data.hires(), "1088x1920")):
        for r in rows:
            if r["model"] != "YOLO26m":
                continue
            kw = dict(input=size, precision=r["precision"])
            if r["map"] is not None and r["key"] != "y-fp16n":
                add(g, f"{size}.{r['key']}.map", r["map"], "mAP50-95", f"{note}. {r['label'].strip()}, COCO val2017", {"report": r["source"], "run_ids": [r["map_run"]]}, **kw)
                chart.append({"label": r["label"].strip(), "map": r["map"]})
            for m, k in (("plain", False), ("graph", True)):
                add(g, f"{size}.{r['key']}.{m}", r[m], "ms", f"{note}. {r['label'].strip()}, batch 1, model-only latency", {"report": r["source"], "run_ids": r["ids"]}, cuda_graph=k, measured="model-only", **kw)
                if r["ref"]:
                    add(g, f"{size}.{r['key']}.{m}.vs_fp16", data.gain(r, rows, m), "%", f"{r['label'].strip()} against FP16 of the same round, model-only", {"report": r["source"]}, cuda_graph=k, derived="(INT8 / FP16 - 1) x 100", **kw)
    s = json.loads((RESULTS_DIR / "R1_yolo_scores_1920.json").read_text())["configs"]
    for c, name in (("fp16", "FP16"), ("int8-ultralytics", "INT8, recipe"), (data.D5B, "INT8, recipe + score fix")):
        src = {"report": "reports/R1_2026-12-19.md, 2", "file": "results/R1_yolo_scores_1920.json", "engine": s[c]["engine"]}
        add(g, f"1088x1920.scores.{c}.ge_0_5", s[c]["score_ge_0_5"], "detections", f"{note}. {name}: detections with score >= 0.5 on 100 COCO val2017 images", src, input="1088x1920")
        add(g, f"1088x1920.scores.{c}.max", s[c]["max"], "score", f"{note}. {name}: highest score on those images", src, input="1088x1920")
    rows, order = data.first_image()
    for r in rows:
        who = "own list" if r["source"] == "D5" else "Ultralytics' own export"
        grp = g if r["source"] == "D5" else "5b_yolo26_ultralytics_export"
        src = {"report": "reports/D5c_2026-12-19.md, 2 and 5", "file": "results/D5c_firstimage.json", "first_image": r["first"]}
        add(grp, f"{r['size']}.first_image.highest_score", r["first_image_highest_score"], "score", f"YOLO26m FP32, {who}: highest score in the first calibration image", src, input=r["size"], images=r["images"])
        add(grp, f"{r['size']}.first_image.score_limit", r["score_cap"], "score", f"YOLO26m INT8, {who}: highest score the model can return", src, input=r["size"], images=r["images"])
        first.append({"calibration": who, "input": r["size"], "images": r["images"], "first_image_highest_score": r["first_image_highest_score"], "score_limit": r["score_cap"]})
    for i, r in enumerate(order):
        add(g, f"1088x1920.reordered.{i}", r["score_cap"], "score", "YOLO26m INT8 with 16 own calibration images, " + ("original order" if i == 0 else "only the first image exchanged") + ": highest score the model can return",
            {"report": "reports/D5c_2026-12-19.md, 2 and 5", "file": "results/D5c_capsource.jsonl", "first_image": r.get("first_image", "0000_000000522195.npy")}, input="1088x1920", images=r["images"])
    g = "5b_yolo26_ultralytics_export"
    for t, x in data.ultralytics_export().items():
        name = {"main": "unchanged", "patched": "with the patch"}[t]
        base = f"YOLO26m exported by Ultralytics main (8.4.246), format=engine, int8=True, nms=False, {name}"
        src = {"report": "reports/D5c_2026-12-19.md, 2", "file": "results/D5c_ultra.jsonl"}
        for s in ("640", "1920"):
            add(g, f"{s}.{t}.score_path_qdq", x["score_qdq"][s], "Q/DQ pairs", f"{base}: Q/DQ pairs on the score path", src, input=s)
        add(g, f"640.{t}.map_ultralytics_val", x["val_map"], "mAP50-95", f"{base}: COCO val2017, Ultralytics' own val", src, input="640x640", precision="int8")
        add(g, f"640.{t}.map_shared_eval", x["map"], "mAP50-95", f"{base}: COCO val2017, this repository's evaluation", {"report": src["report"], "run_ids": [x["map_run"]]}, input="640x640", precision="int8")
        add(g, f"1920.{t}.ge_0_5", x["detections"], "detections", f"{base}, {x['images_1920']} calibration images: detections with score >= 0.5 on 100 COCO val2017 images", src, input="1088x1920")
        add(g, f"1920.{t}.max", x["max_score"], "score", f"{base}, {x['images_1920']} calibration images: highest score on those images", src, input="1088x1920")
    return chart, first, [r["score_cap"] for r in order]


def blocks():
    g, b = "6_yolo26_blocks", data.yolo_blocks()
    loss = b["fp16"] - b["base"]
    src = {"report": "reports/D5c_2026-12-19.md, 2"}
    add(g, "loss", loss * 100, "points", "YOLO26m INT8 (recipe + score fix) against FP16, 640x640", src, derived="(FP16 - INT8) x 100", input=640)
    for key, name, m, run in b["rows"]:
        s = {**src, "run_ids": [run]}
        add(g, f"{key}.map", m, "mAP50-95", f"YOLO26m INT8 (recipe + score fix), only this block in FP16: {name}; 640x640, COCO val2017", s, input=640, precision="int8")
        add(g, f"{key}.share", (m - b["base"]) / loss * 100, "% of the loss", f"share of the loss won back: {name}", s, derived="(mAP - base) / (FP16 - base) x 100", input=640)


def f1920():
    rows, _ = data.f1920()
    for (name, r, phase), key in zip(rows, ("before", "after", "trt_fp32", "trt_fp16", "trt_int8")):
        phase = phase or "F1920c"
        add("7_f1920", key, r["map50_95"] if r else "not available yet", "mAP50-95", f"D-FINE-M at 1920x1088, COCO val2017 enlarged to that size, {name}",
            {"report": {"F1920a": "reports/F1920a_2026-12-18.md", "F1920b": "reports/F1920b_2026-12-19.md", "F1920c": "reports/F1920c_2026-12-19.md"}.get(phase, phase), "run_ids": [r["run_id"]] if r else []}, input="1920x1088")


def fp8():
    g, d = "8_fp8", data.fp8()
    rows = {r["name"]: r for r in d["rows"]}
    src = lambda r, s: {"report": "reports/FP8_2026-12-20.md", "round": d["rounds"][s], "files": ["results/FP8.jsonl", "results/FP8_graph.jsonl"], "run_ids": r["ids"]}
    for name in ("fp8-fp16", "int8-d2final", "fp16", "fp8-full-coord"):
        r = rows[name]
        sizes = (640,) if name == "fp8-full-coord" else (640, 1920)
        for s in sizes:
            kw = dict(input=s, precision=name.split("-")[0])
            ms = {"run_ids": [r["map_run"][s]], "report": "reports/FP8_2026-12-20.md"}
            add(g, f"{name}.{s}.map", r["map"][s], "mAP50-95", f"D-FINE-M, {s}x{s if s == 640 else 1088}{'' if s == 640 else ' (adapted weights)'}, COCO val2017, {r['label']}", ms, **kw)
            if name != "fp16":
                add(g, f"{name}.{s}.loss", r["loss"][s], "points", f"{r['label']}: loss against FP16 at {s}", ms, derived="(mAP FP16 - mAP) x 100", **kw)
        if name == "fp8-full-coord":
            continue
        add(g, f"{name}.1920.graph", r["graph"][1920], "ms", f"D-FINE-M, 1920x1088, batch 1, {r['label']}, model-only latency with a CUDA Graph", src(r, 1920), cuda_graph=True, measured="model-only", input=1920)
        if name != "fp16":
            add(g, f"{name}.1920.graph.vs_fp16", data.fp8_gain(d["rows"], name, 1920, "graph"), "%", f"{r['label']} against FP16 of the same round, 1920x1088, with a CUDA Graph",
                src(r, 1920), cuda_graph=True, derived="(latency / FP16 latency - 1) x 100", input=1920)
    for n in ("fp8-bb", "fp8-attn"):
        t = d["diag"][n]
        add(g, f"{n}.640.map", t["map50_95"], "mAP50-95", {"fp8-bb": "D-FINE-M, 640, backbone, encoder and decoder FP8, attention MatMuls FP16",
                                                        "fp8-attn": "D-FINE-M, 640, backbone FP16, encoder, decoder and attention MatMuls FP8"}[n] + ", COCO val2017, one build",
            {"report": "reports/FP8_2026-12-20.md", "run_ids": [t["run_id"]]}, input=640, precision="fp8")
    return [{"config": n, "map_640": rows[n]["map"][640], "map_1920": rows[n]["map"].get(1920), "graph_1920_ms": rows[n]["graph"][1920][0] if rows[n]["graph"][1920] else None}
            for n in ("fp16", "int8-d2final", "fp8-fp16")]


FIGURES = {
    "ladder_640": "mAP: D1, D2_kademeli, D5 and D5c rows; latency: D1b (D-FINE-M FP32), D2yan round (D-FINE-M FP16 and INT8), D5 day round (YOLO26m FP32), D5c round (YOLO26m FP16 and INT8). Entries 2_cuda_graph.640.*, 3_dfine_accuracy.*, 5a_yolo26_own_pipeline.640x640.*",
    "end_to_end_1920": "results/U1.jsonl and results/U2.jsonl, INT8. Entries 1_end_to_end.int8.*",
    "int8_gain": "D2yan round (D-FINE-M) and D5c round (YOLO26m). Entries 2_cuda_graph.*.int8_gain.* and 5a_yolo26_own_pipeline.*.y-int8.*.vs_fp16",
    "yolo_scores_1920": "results/R1_yolo_scores_1920.json, limit from results/D5_head_scales.json. Entries 5a_yolo26_own_pipeline.1088x1920.scores.*",
    "camera_latency": "results/U3_e2e.jsonl, INT8, 3 frames or batches in flight; not used in this file",
}


def md(doc):
    cell = lambda v: "; ".join(map(str, v)) if isinstance(v, list) else {True: "yes", False: "no"}.get(v, v) if isinstance(v, bool) else str(v)
    out = ["# Sources for the LinkedIn carousel\n", "Generated by `scripts/linkedin_sources.py` from `results/`; `sources.json` holds the same entries. Values are not rounded. "
           "`[low, high]` is the fastest and slowest of three engine builds. *derived* marks a value calculated from other rows.\n",
           "**Keep apart:** group 5a is this repository's own YOLO26m pipeline, group 5b is Ultralytics' own export.\n"]
    for note in doc["notes"]:
        out.append(f"- {note}")
    for g in dict.fromkeys(e["group"] for e in E):
        out += [f"\n## {g}\n", "| id | Value | Unit | What | CUDA Graph | Source |", "|---|---|---|---|---|---|"]
        for e in (x for x in E if x["group"] == g):
            s, r = e["source"], e["source"].get("run_ids", [])
            src = "; ".join([str(s[k]) for k in ("report", "round", "file", "row", "engine", "first_image", "onnx") if k in s] + ([f"`{r[0]}`" + (f" and {len(r) - 1} more" if len(r) > 1 else "")] if r else []))
            val = cell(e["value"]) + (f" [{e['low']}, {e['high']}]" if "low" in e else "")
            out.append(f"| {e['id'].split('.', 1)[1]} | {val} | {e['unit']} | {e['what']}{' *(derived: ' + e['derived'] + ')*' if 'derived' in e else ''} | {cell(e['cuda_graph']) if 'cuda_graph' in e else '–'} | {src} |")
    out += ["\n## Chart data\n", "Values to plot; nothing is drawn here.\n"]
    for name, rows in doc["charts"].items():
        for sub, part in (rows.items() if isinstance(rows, dict) else [("", rows)]):
            keys = list(part[0])
            out += [f"**{name}{' ' + sub if sub else ''}**\n", "| " + " | ".join(keys) + " |", "|" + "---|" * len(keys), *("| " + " | ".join(cell(r[k]) for k in keys) + " |" for r in part), ""]
    out += ["## Which rows the figures in docs/figures/ are drawn from\n", "| Figure | Rows |", "|---|---|", *(f"| {k} | {v} |" for k, v in FIGURES.items())]
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    charts = {"waterfall_fps": waterfall(), "cuda_graph": graph(), "dfine_accuracy": dfine()}
    regression()
    charts["yolo_accuracy"], charts["first_image"], order = yolo()
    charts["first_image_reordered"] = [{"order": "original", "score_limit": order[0]}, {"order": "first image exchanged", "score_limit": order[1]}]
    blocks(), f1920()
    charts["fp8"] = fp8()
    dup = [k for k, n in Counter(e["id"] for e in E).items() if n > 1]
    assert not dup, dup
    empty = [e["id"] for e in E if e["value"] is None or (e["source"].get("run_ids") == [] and e["group"] != "7_f1920")]
    assert not empty, empty
    doc = {"generated_by": "scripts/linkedin_sources.py", "notes": [
        "Reformat layers: the step from 3 to 31 FP16-to-INT8 reformats in the backbone belongs to D4's variant with only the downsample and aggregation convolutions in INT8, not to a backbone that is INT8 as a whole. Both are listed in group 3.",
        "Waterfall: the gain from 3 frames in flight is measured inside U2's round, which starts from its own measurement of one frame at a time, so that bar does not start exactly where the last U1 step ends.",
        "GPU ceiling: one value is for the whole frame graph (pre-processing, engine, post-processing), the other for the engine alone. The frame-graph ceiling comes from a separate CUDA event measurement; the measured throughput with 3 frames in flight is slightly above it, so call it an estimate, not a hard limit.",
        "YOLO26m, INT8 recipe row: its speed comes from another round than the other INT8 rows; compare it only through its own vs_fp16 value.",
    ], "entries": E, "charts": charts, "figures": FIGURES}
    files = {OUT / "sources.json": json.dumps(doc, indent=1, ensure_ascii=False) + "\n", OUT / "sources.md": md(doc)}
    if args.check:
        stale = [p.name for p, t in files.items() if not p.exists() or p.read_text() != t]
        print("stale:" if stale else "up to date", *stale)
        sys.exit(bool(stale))
    OUT.mkdir(parents=True, exist_ok=True)
    for path, t in files.items():
        path.write_text(t)
        print(path.relative_to(ROOT), len(E), "entries")


if __name__ == "__main__":
    main()
