# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""R1: write docs/RESULTS.md, and the result block of README.md, from results/ (release_data.py).

  python scripts/release_tables.py            write both files (main environment)
  python scripts/release_tables.py --check    exit 1 if a file differs from what results/ gives now

No number in the two outputs is typed by hand. README.md gets the text between its RESULTS markers.
F1920c and D5c rows appear by themselves once their result files are in results/ (release_data.f1920, yolo_blocks).
"""

import argparse
import sys

import release_data as data
from common import ROOT

OUT, README = ROOT / "docs" / "RESULTS.md", ROOT / "README.md"
START, END = "<!-- RESULTS:START (scripts/release_tables.py) -->", "<!-- RESULTS:END -->"
NSTART, NEND = "<!-- NOTES:START (scripts/release_tables.py) -->", "<!-- NOTES:END -->"
NVIDIA_ISSUE = "The issue: [NVIDIA/TensorRT#5020](https://github.com/NVIDIA/TensorRT/issues/5020)."
ULTRALYTICS_PR = ("The pull request, merged on 20 December 2026: [ultralytics/ultralytics#27859](https://github.com/ultralytics/ultralytics/pull/27859). "
                  "Validation posted on the pull request page by Glenn Jocher (Ultralytics) (these numbers are from that page, not from `results/`): on Blackwell the cap was 0.3330; "
                  "COCO val2017 at 640, mAP50-95 before → after: YOLO26n 0.3894 → 0.3927, YOLO26s 0.4682 → 0.4699, YOLO26m 0.5154 → 0.5196.")


def n(v, d=3):
    return "–" if v is None else f"{v:.{d}f}"


def span(s, d=3):
    return f"{n(s[0], d)} [{n(s[1], d)}–{n(s[2], d)}]" if s else "not measured"


def signed(v, d=1, unit="%"):
    return "–" if v is None else f"{v:+.{d}f}{unit}"


def table(head, body, left=1):
    align = "".join("---|" if i < left or h in ("Phase", "Row") else "---:|" for i, h in enumerate(head))
    return "\n".join(["| " + " | ".join(head) + " |", "|" + align,
                      *("| " + " | ".join(r) + " |" for r in body)])


def ladder():
    rows = data.ladder()
    fp16 = {r["model"]: r["map"] for r in rows if r["precision"] == "fp16"}
    body = []
    for r in rows:
        if r["key"] == "y-fp16n":
            continue
        loss = (r["map"] - fp16[r["model"]]) * 100 if r["precision"] == "int8" else None
        body.append([r["model"], r["label"].strip(), n(r["map"], 4), n(r["map_ort"], 4), signed(loss, 2, ""), span(r["plain"]), span(r["graph"]),
                     signed(data.gain(r, rows, "plain")), signed(data.gain(r, rows, "graph")), r["source"]])
    return table(["Model", "Runtime and precision", "mAP50-95", "mAP, ONNX Runtime", "Loss vs FP16 (points)", "Model-only ms", "Model-only ms, CUDA Graph",
                  "INT8 vs FP16", "INT8 vs FP16, CUDA Graph", "Phase"], body, 2)


def hires():
    rows = data.hires()
    return table(["Model", "Runtime and precision", "Model-only ms", "Model-only ms, CUDA Graph", "End-to-end ms, CPU pre-processing", "INT8 vs FP16",
                  "INT8 vs FP16, CUDA Graph", "Phase"],
                 [[r["model"], r["label"], span(r["plain"]), span(r["graph"]), span(r["e2e"], 2), signed(data.gain(r, rows, "plain")),
                   signed(data.gain(r, rows, "graph")), r["source"]] for r in rows], 2)


def end_to_end():
    rows = data.end_to_end()
    body = []
    for p, name in (("int8", "INT8 (D2 final)"), ("fp16", "FP16")):
        prev = None
        for r in (x for x in rows if x["precision"] == p):
            body.append([name, r["name"], span(r["fps"], 1), "–" if prev is None or r["step"] == "u2-ref" else signed(r["fps"][0] - prev, 1, ""),
                         span(r["lat"], 2), n(r["p95"][0], 2), r["source"]])
            prev = r["fps"][0]
    return table(["Precision", "Step", "FPS", "FPS change", "Latency ms, median", "p95 ms", "Phase"], body, 2)


def cameras():
    rows = data.cameras()
    labels = [c[2] for c in data.CAMS]
    cell = lambda c: f"{n(c['lat'][0], 2)} / {n(c['p99'][0], 2)}" + (f", **{100 * c['missed'] / c['offered']:.0f}% missed**" if c["missed"] / c["offered"] >= 0.005
                                                                    else "") if c else "–"
    body = [[{"fp16": "FP16", "int8": "INT8 (D2 final)"}[r["precision"]], r["name"], span(r["fps"], 1), n(r["lat_max"][0], 2),
             *(cell(r["cams"].get(x)) for x in labels)] for r in sorted(rows, key=lambda r: r["precision"] != "int8")]
    return table(["Precision", "Configuration", "Highest total FPS", "Latency ms at that load", *labels], body, 2) + f"\n\nPhase: {rows[0]['source']}."


def mha():
    return table(["D-FINE-M, INT8 encoder and decoder", "mAP50-95", "Phase", "Row"],
                 [[name, n(r["map50_95"], 4), phase, f"`{r.get('run_id') or r['onnx'].split('/')[-1]}`"] for name, r, phase in data.mha() if r])


def score():
    return table(["YOLO26m", "mAP50-95 at 640", "Highest score at 640", "Highest score at 1088x1920", "Detections ≥ 0.5 at 1088x1920, TensorRT", "same, ONNX Runtime"],
                 [[r["name"], n(r["map"], 4), n(r["cap640"], 3) if r["cap640"] else "no cap", n(r["cap1920"], 3) if r["cap1920"] else "no cap",
                   str(r["trt"]), str(r["ort"])] for r in data.yolo_score()])


def first_image():
    rows, order = data.first_image()
    who = {"D5": "this repository's list", "Ultralytics main": "Ultralytics' own export"}
    a = table(["Calibration", "Size", "Images", "Highest score in the first image", "Highest score the INT8 model can return"],
              [[who[r["source"]], r["size"], str(r["images"]), n(r["first_image_highest_score"]), n(r["score_cap"])] for r in rows], 2)
    return a + (f"\n\nThe same 16 images at 1088x1920 with only the first one exchanged: the limit moves from {n(order[0]['score_cap'])} to {n(order[1]['score_cap'])}.")


def ultralytics():
    u = data.ultralytics_export()
    return table(["", "Q/DQ pairs on the score path", "mAP50-95 at 640, Ultralytics val", "mAP50-95 at 640, this repository's evaluation", "Detections ≥ 0.5 at 1088x1920", "Highest score at 1088x1920"],
                 [[{"main": "unchanged", "patched": "score selection in float"}[t], str(x["score_qdq"]["640"]), n(x["val_map"], 4), n(x["map"], 4), str(x["detections"]), n(x["max_score"])]
                  for t, x in u.items()]) + f"\n\nThe 1088x1920 exports use {u['main']['images_1920']} calibration images."


def blocks():
    b = data.yolo_blocks()
    if not b:
        return None
    loss = b["fp16"] - b["base"]
    return table(["Block left in FP16 (everything else as in \"recipe + score fix\")", "mAP50-95", "Points won back", "Share of the loss"],
                 [["none", n(b["base"], 4), "–", f"loss {loss * 100:.2f} points"],
                  *([name, n(m, 4), signed((m - b["base"]) * 100, 2, ""), f"{(m - b['base']) / loss * 100:.0f}%"] for _, name, m, _ in b["rows"])])


def f1920():
    rows, lat = data.f1920()
    body = [[name, n(r["map50_95"], 4), n(r["ap_small"], 4), phase, f"`{r['run_id']}`"] for name, r, phase in rows if r]
    out = table(["D-FINE-M, val2017 at 1920x1088 (upscaled COCO)", "mAP50-95", "AP small", "Phase", "Row"], body)
    missing = sorted({p for _, r, p in rows if not r})
    if missing:
        out += f"\n\nNot in `results/` yet: {', '.join(missing)}."
    if lat:
        out += "\n\n" + table(["Engines, one round", "Model-only ms", "Model-only ms, CUDA Graph"],
                              [[f"{ {'f1920': 'adapted weights', 'd2b': '640-trained weights'}[w]}, {p.upper()}", span(d.get("model")), span(d.get("graph"))]
                               for (w, p), d in sorted(lat.items())])
    return out


def notes():
    """The two sentences about F1920c's diagnosis variant and D2c (README and docs/RESULTS.md); numbers from results/."""
    out = {}
    diag = data.f1920_diag()
    if diag:
        fp16, var = diag
        main = data.f1920()[0][4][1]
        out["diag"] = (f"On the 1920x1088-adapted D-FINE-M, INT8 (D2 final) reaches mAP50-95 {main['map50_95']:.4f} against {fp16['map50_95']:.4f} for FP16, a loss of {(fp16['map50_95'] - main['map50_95']) * 100:.2f} points. "
                       f"A diagnostic variant that leaves the first half of the encoder in FP16 reaches {var['map50_95']:.4f}, a loss of {(fp16['map50_95'] - var['map50_95']) * 100:.2f} points"
                       + diag_speed() + ".")
        out["warn1920"] = ek_warning()
    c = data.d2c()
    if c:
        lo, hi = min(c["loss"].values()), max(c["loss"].values())
        out["d2c"] = (f"The INT8 loss of D-FINE-M at 640x640 is {c['loss']['D2']:.2f} points for the calibration list used here, but changing only the first image of that list "
                      f"moved it between {lo:.2f} and {hi:.2f} points; the main number did not change.")
    d = data.fp8()
    by = {r["name"]: r for r in d["rows"]}
    f, q = by["fp8-fp16"], by["int8-d2final"]
    g = lambda r, s: -data.fp8_gain(d["rows"], r["name"], s, "graph")
    out["fp8"] = (f"FP8 (E4M3) in the layers where INT8 (D2 final) is used loses {f['loss'][640]:.2f} points at 640x640 and {f['loss'][1920]:.2f} at 1920x1088 (adapted weights), against {q['loss'][640]:.2f} and {q['loss'][1920]:.2f} for INT8. "
                  f"With a CUDA Graph it is {g(f, 640):.1f}% faster than FP16 at 640x640 and {g(f, 1920):.1f}% at 1920x1088, against {g(q, 640):.1f}% and {g(q, 1920):.1f}% for INT8.")
    out["fp8ada"] = ADA
    out["swap"] = ek_swap_note()
    out["method"] = ek_method_note()
    return out


def diag_speed():
    d = data.ek()["diag"]
    g = d["graph"]
    keep = (g["fp16"][0] - g["diag-pan-decoder"][0]) / (g["fp16"][0] - g["int8-d2final"][0]) * 100
    return (f"; with a CUDA Graph it takes {g['diag-pan-decoder'][0]:.3f} ms against {g['fp16'][0]:.3f} ms for FP16 and {g['int8-d2final'][0]:.3f} ms for INT8, "
            f"which is {keep:.0f}% of INT8's gain")


def fp8():
    d = data.fp8()
    rows = d["rows"]
    cell = lambda r, k, s: f"{n(r[k][s][0])} ({signed(data.fp8_gain(rows, r['name'], s, k))})" if r[k][s] and r["name"] != "fp16" else (n(r[k][s][0]) if r[k][s] else "not measured")
    body = [[r["label"], n(r["map"].get(640), 4), n(r["loss"].get(640), 2) if r["name"] != "fp16" else "–", n(r["map"].get(1920), 4),
             n(r["loss"].get(1920), 2) if r["name"] != "fp16" else "–", cell(r, "plain", 640), cell(r, "graph", 640), cell(r, "plain", 1920), cell(r, "graph", 1920)]
            for r in rows]
    t = table(["D-FINE-M", "mAP50-95 640", "Loss vs FP16, 640 (points)", "mAP50-95 1920", "Loss vs FP16, 1920 (points)", "Model-only ms, 640",
               "Model-only ms, 640, CUDA Graph", "Model-only ms, 1920", "Model-only ms, 1920, CUDA Graph"], body)
    dg = d["diag"]
    return (t + f"\n\nBatch 1, build 1 for mAP, median over three builds for latency, in brackets the change against FP16 of the same round (FP8 rounds {d['rounds'][640]} and {d['rounds'][1920]}). "
            "The 1920 columns use the 1920x1088-adapted weights (section 6). fp8-full-coord was not measured at 1920.\n\n"
            f"Where the FP8 loss sits (640, build 1, one build each): backbone, encoder and decoder FP8 with the attention MatMuls in FP16 (fp8-bb): {n(dg['fp8-bb']['map50_95'], 4)}; "
            f"backbone FP16, encoder, decoder and attention MatMuls FP8 (fp8-attn): {n(dg['fp8-attn']['map50_95'], 4)}.\n\n"
            + ADA)


ADA = ("On the RTX 4080 (Ada), TensorRT 11.5 and 10.16 do not accept FP8 and INT8 in the same network (an error at build time; the engine builder allows it only on Blackwell and later), "
       "so no engine mixes the two.")


def ek_tables():
    """Section 9: the extra measurements. Time per frame is the batch time divided by the batch."""
    e = data.ek()
    pc = lambda a, b: signed((a[0] / b[0] - 1) * 100) if a and b else "–"
    cell = lambda v, ref: n(v[0]) if ref is v else f"{n(v[0])} ({pc(v, ref)})"
    body, miss = [], []
    for t in e["trend"]:
        if not t["round"]:
            miss.append(f"{t['size']} batch {t['batch']}")
            continue
        st = t["st"]
        row = [str(t["size"]) if t["size"] == 640 else "1920x1088", str(t["batch"])]
        for k in ("graph", "plain"):
            ref = st["fp16"][k]
            row += [cell(st[c][k], ref) for c in ("fp16", "fp8", "int8")]
        body.append(row)
    trend = table(["Input", "Batch", "FP16, CUDA Graph", "fp8-fp16, CUDA Graph", "INT8 (D2 final), CUDA Graph", "FP16", "fp8-fp16", "INT8 (D2 final)"], body, 2)
    rounds = "; ".join(f"{t['size']} batch {t['batch']}: {t['round']}" for t in e["trend"] if t["round"])
    d = e["diag"]
    g, pl = d["graph"], d["plain"]
    keep = lambda x, b0, b1: (b0[0] - x[0]) / (b0[0] - b1[0]) * 100
    dg = table(["D-FINE-M at 1920x1088 (adapted weights), batch 1", "mAP50-95", "Model-only ms", "Model-only ms, CUDA Graph", "Share of INT8's gain kept, CUDA Graph"],
               [["FP16 (AutoCast)", n(d["fp16_map"], 4), span(pl["fp16"]), span(g["fp16"]), "–"],
                ["INT8 (D2 final)", n(data.f1920()[0][4][1]["map50_95"], 4), span(pl["int8-d2final"]), span(g["int8-d2final"]), "100%"],
                ["FP8, same layers as D2 final (fp8-fp16)", n(data.fp8()["rows"][2]["map"][1920], 4), span(pl["fp8-fp16"]), span(g["fp8-fp16"]), f"{keep(g['fp8-fp16'], g['fp16'], g['int8-d2final']):.0f}%"],
                ["INT8, first half of the encoder in FP16 (diagnosis variant)", n(d["map"], 4), span(pl["diag-pan-decoder"]), span(g["diag-pan-decoder"]),
                 f"{keep(g['diag-pan-decoder'], g['fp16'], g['int8-d2final']):.0f}%"]])
    refs = e["swap_refs"]
    sw = table(["Scales taken from the first-typical model into the first-high model", "Tensors", "mAP50-95, ONNX Runtime", "mAP50-95, TensorRT (build 1)", "Row"],
               [["none (the first-high model)", "0", n(refs["high"]["ort"], 4), n(refs["high"]["trt"], 4), f"`{refs['high']['trt_run']}`"],
                *([x["label"], str(x["tensors"]), n(x["ort"], 4), n(x["trt"], 4) if x["trt"] else "not measured", f"`results/{x['file']}`" + (f", `{x['trt_run']}`" if x["trt_run"] else "")]
                  for x in e["swaps"]),
                ["all (the first-typical model)", "–", n(refs["typical"]["ort"], 4), n(refs["typical"]["trt"], 4), f"`{refs['typical']['trt_run']}`"]], 1)
    fi = table(["First image of the 1920x1088 calibration list", "File", "mAP50-95, TensorRT (build 1)", "Loss vs FP16 (points)", "AP small", "mAP50-95, ONNX Runtime", "Row"],
               [[x["name"], x["file"], n(x["trt"], 4), n((e["first_fp16"] - x["trt"]) * 100, 2), n(x["ap_small"], 4), n(x["ort"], 4) if x["ort"] else "not measured", f"`{x['run']}`"]
                for x in e["first"]], 2)
    nz = e["noise"]
    return {"trend": trend, "rounds": rounds, "missing": miss, "diag": dg, "swaps": sw, "first": fi, "noise": nz, "images": e["images"], "e": e}


def ek_warning():
    """The caveat that goes next to every 1920x1088 INT8 (D2 final) mAP; numbers from results/."""
    f = data.ek()["first"]
    return (f"The 1920x1088 INT8 result depends strongly on the first image of the calibration list: changing only the first image moved mAP50-95 from {f[0]['trt']:.4f} "
            f"to {f[1]['trt']:.4f} (typical image) and {f[2]['trt']:.4f} (highest-score image); each is one build, and ONNX Runtime agrees within 0.002 (section 9).")


def ek_swap_note():
    e = data.ek()
    bb = next(x for x in e["swaps"] if x["name"] == "bb")
    r = e["swap_refs"]
    return (f"At 640x640 the loss points to the scales of the three backbone outputs that feed the encoder's input_proj convolutions: replacing only these three scales of the first-high model "
            f"with those of the first-typical model moves TensorRT mAP50-95 from {r['high']['trt']:.4f} to {bb['trt']:.4f} (ONNX Runtime {r['high']['ort']:.4f} to {bb['ort']:.4f}). "
            "It is one build, no single tensor was swapped alone, and it was not tested at 1920x1088. Next step: calibrate these three tensors independently of the first image (max or percentile).")


def ek_method_note():
    e = data.ek()
    nz = e["noise"]
    lo, hi = min(nz["int8"] + nz["fp8"]), max(nz["int8"] + nz["fp8"])
    return (f"Two builds of the same INT8 or FP8 ONNX differ in {lo} to {hi} detections (score at least 0.5) on {e['images']} images (FP16: {min(nz['fp16'])} to {max(nz['fp16'])}), "
            "so every configuration is measured with three builds.")


def results_md():
    v = data.versions()
    rows, bad = data.off_lock()
    spread = {r["key"]: r["plain"][2] - r["plain"][1] for r in data.ladder()}
    parts = [f"""# Results

Generated by `scripts/release_tables.py` from the rows in `results/`. Do not edit by hand.

**Setup.** {v['gpu']}, driver {v['driver']}, WSL2, TensorRT {v['tensorrt']}, PyTorch {v['torch']}, Python {v['python']}. Batch 1 unless a table says otherwise.
The GPU clock is locked at 2505 MHz for every latency value here, and sampled during each run: {bad} of {rows} end-to-end rows (U1 to U3) contain a sample off the lock.

**How to read the latency columns**

- *Model-only*: one inference with inputs and outputs on the GPU, synchronized after each call.
- *CUDA Graph*: the same engine captured once into a CUDA Graph and replayed. It removes most of the per-call launch overhead.
- *End-to-end*: from the decoded image or frame in host memory to the final boxes in host memory.
- Values are `median [fastest–slowest build]`: every configuration is built three times, a build's value is the median of three repeats (1000 iterations each for model-only).
- INT8 is compared with the FP16 engines measured in the same round. Differences between rounds are not results.
- Without a CUDA Graph, some repeats at 640x640 fall into a slower mode. It widens the brackets (FP16: {n(spread['d-fp16'], 1)} ms between the builds of D-FINE-M, {n(spread['y-fp16'], 1)} ms for YOLO26m) and moves some medians.
  The cause is not known. The CUDA Graph columns do not show it and are the better basis for the INT8 gain at 640.

**Accuracy** is COCO val2017 (5000 images, pycocotools), measured on build 1. "mAP, ONNX Runtime" is the same quantized model run by ONNX Runtime, a check that TensorRT computes what the model says.
"""]
    parts.append("## 1. Precision ladder at 640x640, batch 1\n\n" + ladder() + "\n\n"
                 "- *D2 final*: encoder and decoder in INT8; backbone, the attention MatMuls and the box arithmetic in FP16.\n"
                 "- *Ultralytics recipe*: the INT8 settings of Ultralytics 8.4.242 applied here with this repository's calibration images; not an engine exported by Ultralytics.\n"
                 "- *Score fix*: the head's score selection is left in float (section 5.2). *Class branch*: the head's class branch is left in float too (section 5.3); this is the main INT8 configuration.\n"
                 "- PyTorch and TensorRT FP32 were measured before the CUDA Graph column existed.")
    parts.append("## 2. High resolution, batch 1\n\nD-FINE-M at 1920x1088 (width x height), YOLO26m at the same size.\n\n" + hires() + "\n\n"
                 "Accuracy is not given here: both models are trained at 640x640. Section 6 has the accuracy of D-FINE-M weights adapted to this size.")
    parts.append("## 3. End-to-end at 1920x1080: from frame to boxes\n\nD-FINE-M at 1920x1088. A 1920x1080 uint8 RGB frame in host memory goes in, the final boxes come back to host memory.\n"
                 "Each step contains the steps above it. Up to the fused kernel one frame is processed at a time; with several frames in flight the throughput rises and so does the latency of each frame.\n"
                 "The detections of every step equal those of the CPU path on 200 frames.\n\n" + end_to_end())
    parts.append("## 4. Two cameras\n\nD-FINE-M at 1920x1088, two 1920x1080 streams on one GPU. Camera columns: median / p99 latency in ms, from the arrival of a frame to its boxes.\n"
                 "Batch 2 waits for the other camera's frame. A frame that arrives while every slot is busy is missed.\n\n" + cameras())
    parts.append("## 5. Findings\n\n### 5.1 TensorRT 11.5 can compute a fused attention wrongly\n\n"
                 "TensorRT 11.5 fuses the two MatMuls and the Softmax of an attention block into one kernel. When an operand reaches the attention through a Transpose, that kernel can give wrong results without any error, in INT8 and in FP16. "
                 "In D-FINE-M it hits the INT8 attention: the same quantized model is correct in TensorRT 10.16 and in ONNX Runtime.\n\n" + mha() + "\n\n"
                 f"A standalone reproducer without model weights: `results/NV_mha_issue/nv_mha_repro.py`. {NVIDIA_ISSUE}")
    b = blocks()
    parts.append("### 5.2 INT8 caps the scores of YOLO26's NMS-free head\n\n"
                 "ModelOpt quantizes the inputs of the `TopK` and `Flatten` nodes that select the detections. These tensors carry class scores, so the calibrated INT8 range becomes an upper limit for every score. "
                 "An INT8 score path clips the scores at the highest score of the first image in the calibration list; in this repository's list for 1920 that is 0.333. "
                 "The reason is the entropy calibration of ONNX Runtime: its histogram starts with the range of the first image, and for these mostly near-zero values the smallest threshold it tries, 65/64 of that range, wins. "
                 "Detections are counted on 100 val2017 images.\n\n" + score() + "\n\n" + first_image() + "\n\nUltralytics' own export (`format=engine, int8=True, nms=False`, main at 8.4.246), unchanged and with the score selection left in float:\n\n" + ultralytics() + f"\n\n{ULTRALYTICS_PR}")
    if b:
        parts.append("### 5.3 Where the rest of YOLO26m's INT8 loss sits\n\n" + b)
    parts.append("## 6. D-FINE-M adapted to 1920x1088\n\nFine-tune of the 640x640 weights on COCO images resized to 1920x1088. COCO images are about 640 pixels wide, so this is upscaled data, not real high-resolution data. "
                 "The weights are not published.\n\n" + f1920() + (f"\n\n{notes()['diag']}" if "diag" in notes() else "") + (f"\n\n**{notes()['warn1920']}**" if "warn1920" in notes() else ""))
    if "d2c" in notes():
        parts.append("## 7. How much the INT8 loss depends on the calibration list\n\n" + notes()["d2c"])
    parts.append("## 8. FP8 (E4M3)\n\nExplicit Q/DQ nodes from ModelOpt, calibrated with max on the same 500 images, TensorRT strongly typed. "
                 "fp8-fp16 has FP8 in the same layers that D2 final has INT8 (encoder and decoder; backbone, attention MatMuls and box arithmetic FP16).\n\n" + fp8()
                 + (f"\n\n**{notes()['warn1920']}**" if "warn1920" in notes() else ""))
    parts.append(ek_section())
    return "\n\n".join(parts) + "\n"


def ek_section():
    t = ek_tables()
    miss = f"\n\nNot measured: {', '.join(t['missing'])}." if t["missing"] else ""
    nz = notes()
    return ("## 9. Extra measurements\n\nReport: [reports/ek_olcumler_2026-12-22.md](../reports/ek_olcumler_2026-12-22.md) (Turkish). Rows: `results/EK*.jsonl`, `results/EK_*.json`.\n\n"
            "### 9.1 Time per frame at batch 1, 4 and 8\n\n"
            "The same Q/DQ ONNX as at batch 1, with only the input batch size changed (the Q/DQ pairs and all scales are equal to batch 1; checked, `reports/ek_olcumler_2026-12-22.md`), engines built three times each. "
            "Median over three builds of the time per frame (batch time divided by the batch), in brackets the change against FP16 of the same round (negative: faster). "
            "The batch 4 and 8 measurements used 8 distinct input images at every size, so that batch 8 at 1920x1088 fits in GPU memory. At 1920x1088 and batch 4 and 8 only the graph measurement was run "
            "(it gives the values without and with a CUDA Graph; the end-to-end measurement was not run), so the no-graph column there is from that measurement and not from latency.py.\n\n" + t["trend"] + f"\n\nRounds: {t['rounds']}.{miss}\n\n"
            "Measured: the advantage of fp8-fp16 over FP16 shrinks as the batch grows, that of INT8 does not. The cause (the share of kernel launch time) is an inference, not measured.\n\n"
            "### 9.2 The diagnosis variant at 1920x1088\n\n" + t["diag"] + f"\n\nBatch 1, one round ({t['e']['diag']['round']}), the speed of the F1920c variant that was not measured before.\n\n"
            "### 9.3 Where the 640x640 loss of the first-high model sits\n\nThe D2c models calibrated with the first-high and first-typical lists, scale of each Q/DQ tensor compared "
            f"({t['e']['tensors_compared']} tensors in both), then scales of chosen tensors in the first-high model replaced by those of the first-typical model.\n\n" + t["swaps"] + f"\n\n{nz['swap']}\n\n"
            "### 9.4 The first image of the 1920x1088 calibration list\n\nAdapted weights, INT8 D2 final placement, the calibration list of F1920c with only the first image changed; TensorRT build 1, all of val2017.\n\n"
            + t["first"] + f"\n\n**{nz['warn1920']}**\n\n{nz['method']}")


def readme_block():
    lad, hi, e2e = data.ladder(), data.hires(), {(r["step"], r["precision"]): r for r in data.end_to_end()}
    by = lambda rows, k: next(r for r in rows if r["key"] == k)
    body = []
    for model, k in (("D-FINE-M", "d"), ("YOLO26m", "y")):
        a, b = by(lad, f"{k}-fp16"), by(lad, f"{k}-int8")
        c, d = by(hi, f"{k}-fp16"), by(hi, f"{k}-int8")
        body.append([model, f"{a['map']:.4f} → {b['map']:.4f}", f"{a['graph'][0]:.2f} → {b['graph'][0]:.2f} ms ({data.gain(b, lad, 'graph'):+.1f}%)",
                     f"{c['graph'][0]:.2f} → {d['graph'][0]:.2f} ms ({data.gain(d, hi, 'graph'):+.1f}%)"])
    f = lambda s: f"{e2e[(s, 'int8')]['fps'][0]:.1f}"
    return (table(["FP16 → INT8, batch 1", "mAP50-95 at 640x640", "Latency at 640x640", "Latency at 1920x1088"], body) +
            "\n\nLatency is model-only with a CUDA Graph, the median over three engine builds at a locked clock.\n\n"
            f"End-to-end, D-FINE-M INT8 on 1920x1080 frames: **{f('b0')} FPS** with CPU pre- and post-processing, **{f('fused')} FPS** with everything in one CUDA Graph, "
            f"**{f('u2-buf3')} FPS** with three frames in flight.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = README.read_text() if README.exists() else ""
    outputs = {OUT: results_md()}
    if START in text and END in text:
        outputs[README] = text[:text.index(START)] + START + "\n" + readme_block() + "\n" + text[text.index(END):]
    if NSTART in text and NEND in text:
        base = outputs.get(README, text)
        n = notes()
        outputs[README] = base[:base.index(NSTART)] + NSTART + "\n" + "\n".join(f"- {n[k]}" for k in ("diag", "warn1920", "d2c", "swap", "fp8", "fp8ada", "method") if k in n) + "\n" + base[base.index(NEND):]
    if args.check:
        stale = [str(p.relative_to(ROOT)) for p, t in outputs.items() if not p.exists() or p.read_text() != t]
        print("stale:" if stale else "up to date", *stale)
        sys.exit(bool(stale))
    for path, t in outputs.items():
        path.write_text(t)
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
