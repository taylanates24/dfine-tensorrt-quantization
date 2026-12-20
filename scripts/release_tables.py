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
ULTRALYTICS_PR = "The pull request: [ultralytics/ultralytics#27859](https://github.com/ultralytics/ultralytics/pull/27859)."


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
                       f"A diagnostic variant that leaves the first half of the encoder in FP16 reaches {var['map50_95']:.4f}, a loss of {(fp16['map50_95'] - var['map50_95']) * 100:.2f} points; its speed was not measured.")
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
    return out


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
                 "The weights are not published.\n\n" + f1920() + (f"\n\n{notes()['diag']}" if "diag" in notes() else ""))
    if "d2c" in notes():
        parts.append("## 7. How much the INT8 loss depends on the calibration list\n\n" + notes()["d2c"])
    parts.append("## 8. FP8 (E4M3)\n\nExplicit Q/DQ nodes from ModelOpt, calibrated with max on the same 500 images, TensorRT strongly typed. "
                 "fp8-fp16 has FP8 in the same layers that D2 final has INT8 (encoder and decoder; backbone, attention MatMuls and box arithmetic FP16).\n\n" + fp8())
    return "\n\n".join(parts) + "\n"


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
        outputs[README] = base[:base.index(NSTART)] + NSTART + "\n" + "\n".join(f"- {n[k]}" for k in ("diag", "d2c", "fp8", "fp8ada") if k in n) + "\n" + base[base.index(NEND):]
    if args.check:
        stale = [str(p.relative_to(ROOT)) for p, t in outputs.items() if not p.exists() or p.read_text() != t]
        print("stale:" if stale else "up to date", *stale)
        sys.exit(bool(stale))
    for path, t in outputs.items():
        path.write_text(t)
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
