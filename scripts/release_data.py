# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""R1: the numbers of docs/RESULTS.md and docs/figures/, read from results/ only.

release_tables.py and release_figures.py share this module, and it reuses the collect functions of the phase report
scripts, so a number in the release is the number of the phase report it comes from. Every entry carries its source: the
phase, the round and the run_ids or result file.

Latency values are (median, lowest, highest) over the builds; a build's value is the median of its repeats. Sessions are
never mixed inside one comparison: each INT8 row names the FP16 row of its own round.
Rows that are not in results/ yet (F1920c, D5c) are left out; their tables appear once the files are merged.
"""

import json
import re
from collections import defaultdict

import d1b_report
import fp8_report
import d2yan_report as d2yan
import d5_report
import d5b_report
import u1_report
import u2_report
import u3_report
from common import RESULTS_DIR

D2_FINAL = "encoder-decoder-noattn-nocoord-entropy-n500"
D5B = "int8-ultralytics+score-fp16"
D5C = D5B + "+h-cls-fp16"  # the main INT8 configuration of YOLO26m (Taylan, 2026-12-19)


def jsonl(name):
    path = RESULTS_DIR / name
    return [json.loads(x) for x in open(path)] if path.exists() else []


def newest(name, pattern):
    hits = [r for r in jsonl(name) if r.get("map50_95") is not None and r.get("status", "valid") == "valid"
            and re.search(pattern, r.get("run_id") or r.get("onnx") or "")]
    return hits[-1] if hits else None


def stats(per_build):
    return d2yan.stats(per_build) if per_build else None


def d1b():
    """config -> {"model", "e2e"} of the WSL2 runs at the locked clock, 3 runs each (builds; processes for PyTorch)."""
    rows = {r["run_id"]: r for r in jsonl("D1b.jsonl")}
    seq = [e for e in json.loads((RESULTS_DIR / "D1b_sequence.json").read_text())
           if len(e["run_ids"]) == 3 and all(rows[i]["status"] == "valid" for i in e["run_ids"])]
    out = {}
    for c in d1b_report.CONFIGS:
        runs = [s for s in seq if s["config"] == c and s["env"] == "wsl2"]
        out[c] = {k: stats({n: [rows[i][f] for i in s["run_ids"]] for n, s in enumerate(runs)})
                  for k, f in (("model", "lat_model_median_ms"), ("e2e", "lat_e2e_median_ms"))}
        out[c]["ids"] = [s["run_ids"][0].rsplit("_r", 1)[0] for s in runs]
    return out


def row(model, label, precision, size, m=None, lat=None, ref=None, source="", ids=(), note="", ort=None, key=""):
    lat = lat or {}
    return {"model": model, "label": label, "precision": precision, "size": size, "batch": 1, "map": m["map50_95"] if m else None,
            "map_run": (m or {}).get("run_id"), "map_ort": ort["map50_95"] if ort else None, "plain": lat.get("model"), "graph": lat.get("graph"),
            "e2e": lat.get("e2e"), "ref": ref, "source": source, "ids": list(ids), "note": note, "key": key}


def gain(r, rows, k):
    """Change of k against the row's FP16 reference, in percent (negative: faster)."""
    ref = next((x for x in rows if x["key"] == r["ref"]), None)
    return (r[k][0] / ref[k][0] - 1) * 100 if ref and r[k] and ref[k] else None


def ladder():
    """640x640, batch 1: the precision ladder of both models."""
    b = d1b()
    rid = d2yan.latest_round()
    dy = d2yan.latency(rid)
    pick = lambda c, s: {"model": stats(dy[("trt11", c, s)]["model"]), "graph": stats(dy[("trt11", c, s)]["graph"]),
                         "e2e": stats(dy[("trt11", c, s)]["e2e"])}
    ids = lambda c, s: list(dy[("trt11", c, s)]["build_ids"].values())
    y = d5b_report.sessions()
    ypick = lambda k: {m: stats(y[k][m]) for m in ("model", "graph", "e2e")}
    yids = lambda k: [v[0] for v in y[k]["ids"].values()]
    ev, oe = d5_report.evals(), d5_report.ort_evals()
    out = [
        row("D-FINE-M", "PyTorch FP32", "fp32", 640, newest("D0.jsonl", "fp32_torch-eval"), b["torch"], source="mAP D0, latency D1b", ids=b["torch"]["ids"],
            key="d-torch"),
        row("D-FINE-M", "TensorRT FP32", "fp32", 640, newest("D1.jsonl", "fp32_tf32-off_trt-eval"), b["fp32"], source="mAP D1, latency D1b",
            ids=b["fp32"]["ids"], key="d-fp32"),
        row("D-FINE-M", "TensorRT FP16", "fp16", 640, newest("D1.jsonl", "fp16_tf32-on-autocast_trt-eval"), pick("fp16", 640),
            source=f"mAP D1, latency D2yan round {rid}", ids=ids("fp16", 640), key="d-fp16"),
        row("D-FINE-M", "TensorRT INT8 (D2 final)", "int8", 640, newest("D2_kademeli.jsonl", f"int8_tf32-on-{D2_FINAL}-b1_trt-eval"),
            pick("d2final", 640), "d-fp16", f"mAP D2, latency D2yan round {rid}", ids("d2final", 640),
            "encoder and decoder INT8; backbone, attention MatMuls and box arithmetic FP16",
            newest("D2_kademeli_ort.jsonl", f"int8_{D2_FINAL}\\.onnx"), "d-int8"),
        row("YOLO26m", "TensorRT FP32", "fp32", 640, ev.get("fp32"), ypick(("d5-day", "640x640", "fp32")), source="D5, day round",
            ids=yids(("d5-day", "640x640", "fp32")), key="y-fp32"),
        row("YOLO26m", "TensorRT FP16", "fp16", 640, ev.get("fp16"), ypick(("d5c", "640x640", "fp16")), source="mAP D5, latency D5c round",
            ids=yids(("d5c", "640x640", "fp16")), key="y-fp16"),
        row("YOLO26m", "TensorRT FP16 ", "fp16", 640, ev.get("fp16"), ypick(("d5-night", "640x640", "fp16")), source="mAP D5, latency D5 night round",
            ids=yids(("d5-night", "640x640", "fp16")), note="the same engines in the round of the recipe row", key="y-fp16n"),
        row("YOLO26m", "TensorRT INT8, Ultralytics recipe", "int8", 640, ev.get("int8-ultralytics"),
            ypick(("d5-night", "640x640", "int8-ultralytics")), "y-fp16n", "D5, night round", yids(("d5-night", "640x640", "int8-ultralytics")),
            "scores capped at 0.975", oe.get("int8-ultralytics"), "y-int8r"),
        row("YOLO26m", "TensorRT INT8, recipe + score fix", "int8", 640, ev.get(D5B), ypick(("d5c", "640x640", D5B)), "y-fp16", "mAP D5b, latency D5c round",
            yids(("d5c", "640x640", D5B)), "the head's score selection in float", oe.get(D5B), "y-int8s"),
        row("YOLO26m", "TensorRT INT8, recipe + score fix + class branch", "int8", 640, ev.get(D5C), ypick(("d5c", "640x640", D5C)), "y-fp16", "D5c",
            yids(("d5c", "640x640", D5C)), "the main INT8 configuration: the head's class branch in float as well", oe.get(D5C), "y-int8"),
    ]
    return out


def hires():
    """1920x1088, batch 1: latency."""
    rid = d2yan.latest_round()
    dy = d2yan.latency(rid)
    y = d5b_report.sessions()
    d = lambda c: {m: stats(dy[("trt11", c, 1920)][m]) for m in ("model", "graph", "e2e")}
    g = lambda k: {m: stats(y[k][m]) for m in ("model", "graph", "e2e")}
    s = "1088x1920"
    i = lambda k: [v[0] for v in y[k]["ids"].values()]
    return [
        row("D-FINE-M", "TensorRT FP16", "fp16", 1920, None, d("fp16"), source=f"D2yan round {rid}", ids=dy[("trt11", "fp16", 1920)]["build_ids"].values(), key="d-fp16"),
        row("D-FINE-M", "TensorRT INT8 (D2 final)", "int8", 1920, None, d("d2final"), "d-fp16", f"D2yan round {rid}",
            dy[("trt11", "d2final", 1920)]["build_ids"].values(), key="d-int8"),
        row("YOLO26m", "TensorRT FP32", "fp32", 1920, None, g(("d5-day", s, "fp32")), source="D5, day round", ids=i(("d5-day", s, "fp32")), key="y-fp32"),
        row("YOLO26m", "TensorRT FP16", "fp16", 1920, None, g(("d5c", s, "fp16")), source="D5c", ids=i(("d5c", s, "fp16")), key="y-fp16"),
        row("YOLO26m", "TensorRT INT8, recipe + score fix", "int8", 1920, None, g(("d5c", s, D5B)), "y-fp16", "D5c", i(("d5c", s, D5B)), key="y-int8s"),
        row("YOLO26m", "TensorRT INT8, recipe + score fix + class branch", "int8", 1920, None, g(("d5c", s, D5C)), "y-fp16", "D5c", i(("d5c", s, D5C)), key="y-int8"),
    ]


U1_STEPS = {"b0": "CPU path: PIL resize, pageable copies, CPU post-processing", "pinned": "+ pinned memory, asynchronous copy",
            "gpupre": "+ pre-processing on the GPU", "gpupost": "+ post-processing on the GPU", "graph": "+ one CUDA Graph for the whole frame",
            "fused": "+ fused pre-processing kernel"}


def end_to_end():
    """1920x1080 uint8 RGB frame in host memory to boxes in host memory, D-FINE-M: U1 steps, then U2's slots."""
    round1 = u1_report.rounds()[-1]
    lat, _ = u1_report.collect(round1)
    out = []
    for p in ("fp16", "int8"):
        for s, name in U1_STEPS.items():
            d = lat[(s, p)]
            out.append({"step": s, "name": name, "precision": p, "lat": stats(d["lat_median_ms"]), "p95": stats(d["lat_p95_ms"]),
                        "fps": stats(d["fps"]), "source": f"U1 round {round1 if s != 'fused' else u1_report.extra_round('fused')}"})
        round2 = u2_report.rounds()[-1]
        d2, _ = u2_report.collect(round2)
        for c, name in (("ref", "same, measured again in U2 (1 slot)"), ("buf2", "2 frames in flight"), ("buf3", "3 frames in flight")):
            x = d2[(c, p, "max")]
            out.append({"step": f"u2-{c}", "name": name, "precision": p, "lat": stats(x["lat_median_ms"]), "p95": stats(x["lat_p95_ms"]),
                        "fps": stats(x["fps"]), "source": f"U2 round {round2}"})
    return out


CAMS = [("cam30-aligned", "cam30-aligned-w2", "2 x 30 FPS, frames arrive together"),
        ("cam30-offset", "cam30-offset-pair", "2 x 30 FPS, half a period apart"),
        ("cam60-aligned", "cam60-aligned-w2", "2 x 60 FPS, frames arrive together"),
        ("cam60-offset", "cam60-offset-pair", "2 x 60 FPS, half a period apart")]
CAM_CONFIGS = [("b1-ref", "batch 1, 1 slot"), ("b1-buf3", "batch 1, 3 slots"), ("b2-ref", "batch 2, 1 slot"), ("b2-buf3", "batch 2, 3 slots")]


def cameras():
    """Two cameras (U3): batch 1 against batch 2. Batch 2 waits for the second camera's frame ("-w2": at most 2 ms, for
    frames that arrive together; "-pair": until it arrives, for offset cameras)."""
    rid, d, sums = u3_report.e2e(None)
    out = []
    for p in ("fp16", "int8"):
        for c, name in CAM_CONFIGS:
            m = d[(c, p, "max")]
            r = {"config": c, "name": name, "precision": p, "fps": stats(m["fps"]), "lat_max": stats(m["lat_median_ms"]), "cams": {},
                 "source": f"U3 round {rid}"}
            for one, two, label in CAMS:
                mode = two if c.startswith("b2") else one
                x = d.get((c, p, mode))
                if x:
                    s = sums[(c, p, mode)]
                    r["cams"][label] = {"lat": stats(x["lat_median_ms"]), "p99": stats(x["lat_p99_ms"]), "missed": s["frames_missed"],
                                        "offered": s["frames_offered"]}
            out.append(r)
    return out


def mha():
    """The TensorRT 11.5 fused INT8 attention fault: the same Q/DQ model in three runtimes, and the workaround."""
    attn = "encoder-decoder-nocoord-entropy-n500"
    return [
        ("INT8 attention, TensorRT 11.5.0.63", newest("D2yan.jsonl", f"int8_tf32-on-{attn}-b1_trt-eval") or None, "D2yan"),
        ("INT8 attention, TensorRT 10.16.1.11", newest("D2yan.jsonl", f"trt10-{attn}-b1_trt-eval"), "D2yan"),
        ("INT8 attention, ONNX Runtime 1.30.0 (same Q/DQ model)", newest("D2yan_ort.jsonl", f"int8_{attn}\\.onnx"), "D2yan"),
        ("attention MatMuls in FP16, TensorRT 11.5.0.63 (D2 final)", newest("D2_kademeli.jsonl", f"int8_tf32-on-{D2_FINAL}-b1_trt-eval"), "D2"),
        ("FP16, TensorRT 11.5.0.63", newest("D1.jsonl", "fp16_tf32-on-autocast_trt-eval"), "D1"),
    ]


def yolo_score():
    """Detections with score >= 0.5 on 100 val2017 images at 1088x1920 (attention check), and the score cap of the Q/DQ."""
    caps = {(m["config"], m["size"]): m["score_cap"] for m in json.loads((RESULTS_DIR / "D5_head_scales.json").read_text())["models"]}
    at, ev = d5b_report.attn_rows(), d5_report.evals()
    out = []
    for c, name in (("fp16", "FP16"), ("int8-ultralytics", "INT8, Ultralytics recipe"), (D5B, "INT8, recipe + score fix")):
        a = at[(c, "1088x1920")]["build1_against_reference"]
        out.append({"name": name, "config": c, "trt": a["detections"], "ort": a["reference_detections"], "cap640": caps.get((c, "640")),
                    "cap1920": caps.get((c, "1920")), "map": ev[c]["map50_95"], "map_run": ev[c]["run_id"]})
    return out


def first_image():
    """D5c: the first calibration image's highest score against the score cap, and the same 16 images in another order."""
    rows = json.loads((RESULTS_DIR / "D5c_firstimage.json").read_text())["rows"]
    return rows, jsonl("D5c_capsource.jsonl")


def ultralytics_export():
    """D5c: Ultralytics main's own INT8 export, unpatched and patched."""
    rows = jsonl("D5c_ultra.jsonl")
    last = lambda kind, tree, size: next(r for r in reversed(rows) if (r["kind"], r["tree"], r["size"]) == (kind, tree, size))
    out = {}
    for t in ("main", "patched"):
        q = {s: next(f for f in last("qdq", t, s)["onnx_files"].values() if f["qdq_pairs"]) for s in ("640", "1920")}
        c = last("count1920", t, "1920")
        ours = next(r for r in reversed(jsonl("D5cU.jsonl")) if f"ultra-{t}-640_trt-eval" in r["run_id"])
        out[t] = {"score_qdq": {s: len(x["score_path_qdq"]) for s, x in q.items()}, "qdq": {s: x["qdq_pairs"] for s, x in q.items()},
                  "val_map": last("ultralytics-val", t, "640")["map50_95"], "map": ours["map50_95"], "map_run": ours["run_id"],
                  "detections": c["detections_score_ge_0_5"], "max_score": c["max_score"],
                  "images_1920": round(500 * last("export", t, "1920")["fraction"])}
    return out


def yolo_blocks():
    """D5c: which block holds YOLO26m's INT8 loss; None until D5c is merged."""
    try:
        import d5c_report
    except ImportError:
        return None
    ev = d5c_report.evals()
    base, fp16 = ev[D5B]["map50_95"], ev["fp16"]["map50_95"]
    out = [(b, d5c_report.NAMES[b], ev[d5c_report.cfg(b)]["map50_95"], ev[d5c_report.cfg(b)]["run_id"]) for b in d5c_report.ORDER if d5c_report.cfg(b) in ev]
    return {"base": base, "fp16": fp16, "rows": out} if out else None


def f1920():
    """1920x1088-adapted D-FINE-M: mAP on val2017 at 1920x1088 before and after the fine-tune, and F1920c's engines."""
    before = next((r for r in jsonl("F1920a.jsonl") if "before" in (r.get("note") or "") and r["status"] == "valid"), None)
    path = RESULTS_DIR / "F1920b_best.json"
    after = None
    if path.exists():
        best = json.loads(path.read_text())
        after = next((r for r in jsonl("F1920b.jsonl") if r["run_id"] == best["eval_run_id"]), None)
    out = [("640-trained weights, PyTorch FP32", before, "F1920a"), ("adapted weights, PyTorch FP32", after, "F1920b")]
    tag = f"f1920-1920x1088-{D2_FINAL}"
    for name, pattern in (("adapted weights, TensorRT FP32", "fp32_tf32-off-1920x1088-f1920-b1_trt-eval"),
                          ("adapted weights, TensorRT FP16", "fp16_tf32-on-1920x1088-f1920-autocast-b1_trt-eval"),
                          ("adapted weights, TensorRT INT8 (D2 final)", f"int8_tf32-on-{tag}-b1_trt-eval")):
        out.append((name, newest("F1920c.jsonl", pattern), "F1920c"))
    lat = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    note = re.compile(r"(f1920|d2b)-(fp16|int8), build (\d)\. F1920c latency round (\S+?)\.")
    for r in jsonl("F1920c.jsonl"):
        m = note.search(r.get("note") or "")
        if m and "_trt-latency_" in r["run_id"] and r["status"] == "valid":
            d = lat[(m.group(1), m.group(2))]
            d["model"][m.group(3)].append(r["lat_model_median_ms"])
            d["graph"][m.group(3)].append(r["lat_model_graph_median_ms"])
    return out, {k: {m: stats(v) for m, v in d.items()} for k, d in lat.items()}


def f1920_diag():
    """F1920c's diagnosis variant that keeps the first half of the encoder in FP16 (INT8 only in the PAN half and the decoder), and its FP16 reference."""
    fp16 = newest("F1920c.jsonl", "fp16_tf32-on-1920x1088-f1920-autocast-b1_trt-eval")
    var = newest("F1920c_diag.jsonl", "diag-pan-decoder-b1_trt-eval")
    return (fp16, var) if fp16 and var else None


def d2c():
    """D2c: mAP loss against FP16 of D2 final at 640x640, and with only the first calibration image changed (two alternatives)."""
    import d2c_report
    fp16 = next((r for r in jsonl("D1.jsonl") if "fp16_tf32-on-autocast_trt-eval" in r["run_id"]), None)
    rows = [(k, t) for k, t, _ in d2c_report.maps() if t]
    if not fp16 or len(rows) < 3:
        return None
    return {"fp16": fp16, "loss": {k: (fp16["map50_95"] - t["map50_95"]) * 100 for k, t in rows}}


def versions():
    """Software and hardware of the main latency rows."""
    r = next(x for x in reversed(jsonl("D5.jsonl")) if "_trt-latency_" in x["run_id"])
    return {k: r[k] for k in ("gpu", "driver", "cuda", "tensorrt", "torch", "modelopt", "python", "env")}


def off_lock():
    """(rows, rows with a clock sample off 2505 MHz) over the release's latency sources."""
    n = bad = 0
    for name in ("U1.jsonl", "U2.jsonl", "U3_e2e.jsonl"):
        for r in jsonl(name):
            if r["status"] == "valid" and "clock_samples_off_lock" in r:
                n, bad = n + 1, bad + (r["clock_samples_off_lock"] > 0)
    return n, bad


FP8_CONFIGS = [("fp16", "TensorRT FP16 (AutoCast)"), ("int8-d2final", "TensorRT INT8 (D2 final)"),
               ("fp8-fp16", "TensorRT FP8, same layers as D2 final (fp8-fp16)"), ("fp8-full", "TensorRT FP8, whole network (fp8-full)"),
               ("fp8-full-coord", "TensorRT FP8, whole network and box arithmetic (fp8-full-coord)")]


def fp8():
    """FP8 round (reports/FP8_2026-12-20.md): per configuration mAP and model-only latency at 640x640 and 1920x1088, batch 1, with the
    FP16 and INT8 D2 final engines of the same latency round. Latency values are (median, lowest, highest) over three builds."""
    lat = {s: fp8_report.latency(s, fp8_report.latest_round(s)) for s in (640, 1920)}
    rnd = {s: fp8_report.latest_round(s) for s in (640, 1920)}
    ref = {s: fp8_report.trt_map("fp16", s)["map50_95"] for s in (640, 1920)}
    out = []
    for name, label in FP8_CONFIGS:
        r = {"name": name, "label": label, "map": {}, "map_run": {}, "loss": {}, "plain": {}, "graph": {}, "ids": []}
        for s in (640, 1920):
            m = fp8_report.trt_map(name, s)
            if m:
                r["map"][s], r["map_run"][s] = m["map50_95"], m["run_id"]
                r["loss"][s] = (ref[s] - m["map50_95"]) * 100
            d = lat[s].get(name)
            r["plain"][s], r["graph"][s] = (fp8_report.stats(d["model"]), fp8_report.stats(d["graph"])) if d else (None, None)
            r["ids"] += [x["run_id"] for x in fp8_report.jsonl("FP8.jsonl") if "_trt-latency_" in x["run_id"] and x["status"] == "valid"
                         and (m2 := fp8_report.NOTE.search(x.get("note") or "")) and m2.group(1) == name and m2.group(2) == str(s) and m2.group(4) == rnd[s]]
        out.append(r)
    diag = {n: fp8_report.trt_map(n, 640) for n in ("fp8-bb", "fp8-attn")}
    return {"rows": out, "rounds": rnd, "diag": diag}


def fp8_gain(rows, name, size, k):
    """Change of a configuration's latency against the FP16 row of the same round, in percent (negative: faster)."""
    by = {r["name"]: r for r in rows}
    a, b = by[name][k][size], by["fp16"][k][size]
    return (a[0] / b[0] - 1) * 100 if a and b else None


def ek():
    """EK round (reports/ek_olcumler_2026-12-22.md): speed of F1920c's diagnosis variant, FP8 and INT8 at batch 1, 4 and 8 (time per frame),
    D2c scale swaps at 640x640 and the first-image trial at 1920x1088. Everything is read from results/ through ek_report.
    Latency values are (median, lowest, highest) over three builds."""
    import ek_report as ek_
    f8 = fp8()
    by = {r["name"]: r for r in f8["rows"]}
    cfg = (("fp16", "fp16"), ("int8", "int8-d2final"), ("fp8", "fp8-fp16"))
    trend = []
    for size in (640, 1920):
        for batch in (1, 4, 8):
            if batch == 1:
                rid = f8["rounds"][size]
                st = {c: {"plain": by[n]["plain"][size], "graph": by[n]["graph"][size]} for c, n in cfg}
            else:
                rid = ek_.find_round(size, batch)
                if not rid:
                    trend.append({"size": size, "batch": batch, "round": None})
                    continue
                lat = ek_.latency(rid, batch)
                st = {c: {"plain": ek_.plain(lat[f"{c}-{size}-bs{batch}"]), "graph": ek_.stats(lat[f"{c}-{size}-bs{batch}"]["graph"])} for c, _ in cfg}
            trend.append({"size": size, "batch": batch, "round": rid, "st": st})
    # diagnosis variant at 1920x1088, batch 1
    rid1 = max(ek_.rounds()["step1"])
    lat = ek_.latency(rid1)
    g = {n: ek_.stats(lat[f"{n}-1920"]["graph"]) for n in ("fp16", "int8-d2final", "fp8-fp16", "diag-pan-decoder")}
    p = {n: ek_.plain(lat[f"{n}-1920"]) for n in g}
    diag = f1920_diag()
    # D2c scale swaps at 640x640
    refs = {k: (t, o) for k, t, o in d2c_report_maps() if k in ("high", "typical")}
    ort = {r["label"]: r for r in jsonl("EK_d2c_ort.jsonl")}
    trt = {r["run_id"].split("d2c-swap-")[1].split("-b1")[0]: r for r in jsonl("EK.jsonl")
           if "d2c-swap-" in r["run_id"] and "_trt-eval_" in r["run_id"] and r["status"] == "valid"}
    swaps = []
    for name, label in (("all", "all compared tensors (control)"), ("top10", "the 10 tensors whose scale changed most"), ("top30", "the 30 tensors whose scale changed most"),
                        ("dec", "decoder tensors"), ("enc", "encoder tensors"), ("bb", "backbone outputs (inputs of the encoder's input_proj)")):
        s = json.loads((RESULTS_DIR / f"EK_d2c_swap_{name}.json").read_text())
        swaps.append({"name": name, "label": label, "tensors": s["tensors_swapped"], "ort": ort[f"onnxruntime swap-{name}"]["map50_95"],
                      "trt": trt[name]["map50_95"] if name in trt else None, "trt_run": trt[name]["run_id"] if name in trt else None, "file": f"EK_d2c_swap_{name}.json"})
    sc = json.loads((RESULTS_DIR / "EK_d2c_scales.json").read_text())
    # first image at 1920x1088
    ch = json.loads((RESULTS_DIR / "EK_d2c1920_first_images.json").read_text())
    ort1920 = {r["label"]: r for r in jsonl("EK_d2c1920_ort.jsonl")}
    runs = {r["run_id"].split("first-")[1].split("-b1")[0]: r for r in jsonl("EK.jsonl")
            if "first-" in r["run_id"] and "_trt-eval_" in r["run_id"] and r["status"] == "valid" and "1920" in r["run_id"]}
    fp16, int8 = f1920_diag()[0], f1920()[0][4][1]
    first = [{"name": "list's own first image", "file": ch["f1920c_first"]["file"], "trt": int8["map50_95"], "ap_small": int8["ap_small"], "ort": None, "run": int8["run_id"]}]
    for k, name in (("typical", "typical image (median score)"), ("high", "highest-score image")):
        first.append({"name": name, "file": ch[k]["file"], "trt": runs[k]["map50_95"], "ap_small": runs[k]["ap_small"],
                      "ort": ort1920[f"onnxruntime first-{k} 1920"]["map50_95"], "run": runs[k]["run_id"]})
    chk = [r for r in jsonl("EK_batch_check.jsonl") if r["status"] == "valid"]
    noise = {c: [r["batch1_build2_against_batch1"]["new_detections"] for r in chk if r["config"] == c] for c in ("fp16", "int8", "fp8")}
    return {"trend": trend, "diag": {"round": rid1, "graph": g, "plain": p, "map": diag[1]["map50_95"], "map_run": diag[1]["run_id"], "fp16_map": diag[0]["map50_95"]},
            "swaps": swaps, "swap_refs": {k: {"trt": t["map50_95"], "ort": o["map50_95"], "trt_run": t["run_id"]} for k, (t, o) in refs.items()},
            "tensors_compared": sc["compared"], "first": first, "first_fp16": fp16["map50_95"], "images": chk[0]["images"], "noise": noise}


def d2c_report_maps():
    import d2c_report
    return d2c_report.maps()
