# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""R1: the figures of the release and of the write-up, docs/figures/*.png and *.svg, from results/ (release_data.py).

  python scripts/release_figures.py [name ...]      (main environment)

  ladder_640            latency and mAP of FP32, FP16 and INT8 at 640x640, D-FINE-M and YOLO26m, with and without a CUDA
                        Graph. release_data.ladder(): mAP from D1, D2, D5, D5b; latency from D1b (D-FINE-M FP32), the
                        D2yan round (D-FINE-M FP16, INT8), D5's day round (YOLO26m FP32) and the D5c round (FP16, INT8)
  end_to_end_1920       FPS of D-FINE-M INT8 from a 1920x1080 frame to boxes, step by step. release_data.end_to_end():
                        results/U1.jsonl (steps) and results/U2.jsonl (frames in flight)
  int8_gain             latency INT8 saves against FP16 of the same round, by input size, with and without a CUDA Graph.
                        release_data.ladder() and hires(): the D2yan round and the D5c round
  yolo_scores_1920      scores of YOLO26m's detections at 1088x1920: FP16, INT8 with the score selection quantized and in float.
                        results/R1_yolo_scores_1920.json (r1_yolo_scores.py), cap from results/D5_head_scales.json
  camera_latency        latency with two cameras, batch 1 against batch 2. release_data.cameras(): results/U3_e2e.jsonl
A figure whose rows are missing is skipped with a message.
"""

import json
import sys

import release_data as data
from common import RESULTS_DIR
from release_style import AQUA, BLUE, GRID, INK, INK2, NEUTRAL, ORANGE, SURFACE, bar, footer, grid, legend, plt, save, titles


def ladder_640():
    rows = {r["key"]: r for r in data.ladder()}
    models = [("D-FINE-M", ["d-fp32", "d-fp16", "d-int8"]), ("YOLO26m", ["y-fp32", "y-fp16", "y-int8"])]
    names = ["FP32", "FP16", "INT8"]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4), gridspec_kw={"height_ratios": [2.1, 1], "hspace": 0.42, "wspace": 0.16})
    fig.subplots_adjust(left=0.075, right=0.98, top=0.80, bottom=0.135)
    for j, (model, keys) in enumerate(models):
        ax, bx = axes[0][j], axes[1][j]
        ax.set_xlim(-0.55, 2.55), ax.set_ylim(0, 5.4)
        for i, k in enumerate(keys):
            for m, dx, color in (("plain", -0.135, ORANGE), ("graph", 0.135, BLUE)):
                s = rows[k][m]
                if s:
                    bar(ax, i + dx, 0, s[0], 0.25, color)
                    ax.text(i + dx, s[0] + 0.09, f"{s[0]:.2f}", ha="center", fontsize=9)
                else:
                    ax.text(i + 0.04, 0.09, "graph not\nmeasured", ha="left", fontsize=7.5, color=INK2)
        ax.set_xticks(range(3), names), ax.set_title(model)
        grid(ax)
        maps = [rows[k]["map"] for k in keys]
        bx.set_xlim(-0.55, 2.55), bx.set_ylim(0.505, 0.5295)
        bx.plot(range(3), maps, color=INK2, linewidth=1, zorder=2)
        bx.scatter(range(3), maps, s=64, color=INK, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        for i, v in enumerate(maps):
            falling = i > 0 and maps[i - 1] - v > 0.005  # keep the label off a steep line
            bx.text(i + (0.09 if falling else 0), v + (0.0012 if falling else 0.0021), f"{v:.4f}", ha="left" if falling else "center", fontsize=9)
        bx.set_xticks(range(3), names), bx.set_yticks([0.51, 0.52])
        grid(bx)
    axes[0][0].set_ylabel("Latency, ms"), axes[1][0].set_ylabel("mAP50-95")
    titles(fig, "What each precision buys at 640x640", "TensorRT 11.5, RTX 4080 at a locked clock, batch 1. Model-only latency, median over three engine builds.\n"
           "Accuracy on COCO val2017. The mAP axis does not start at zero.")
    legend(fig, [("single call", ORANGE), ("replayed as a CUDA Graph", BLUE)], loc="upper right", bbox_to_anchor=(0.985, 0.985), ncol=1)
    footer(fig, "INT8: D-FINE-M with backbone, attention and box arithmetic in FP16; YOLO26m with the head's score selection and class branch in FP16.\n"
                "FP32 and the other precisions come from different measurement rounds.")
    save(fig, "ladder_640")


def end_to_end_1920():
    rows = {r["step"]: r for r in data.end_to_end() if r["precision"] == "int8"}
    steps = [("pinned", "Pinned memory,\nasync copy"), ("gpupre", "Pre-processing\non the GPU"), ("gpupost", "Post-processing\non the GPU"),
             ("graph", "One CUDA\nGraph"), ("fused", "Fused pre-\nprocessing")]
    fps = lambda k: rows[k]["fps"][0]
    fig, ax = plt.subplots(figsize=(10.4, 5.6))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.80, bottom=0.21)
    labels = ["CPU path"] + [x for _, x in steps] + ["One frame\nat a time", "3 frames\nin flight", "Pipelined"]
    ax.set_xlim(-0.6, len(labels) - 0.4), ax.set_ylim(0, 275)
    w = 0.46
    bar(ax, 0, 0, fps("b0"), w, NEUTRAL)
    ax.text(0, fps("b0") + 5, f"{fps('b0'):.1f}", ha="center", fontweight="bold")
    prev = fps("b0")
    for i, (k, _) in enumerate(steps, 1):
        ax.plot([i - 1 + w / 2, i - w / 2], [prev, prev], color=INK2, linewidth=0.8)
        bar(ax, i, prev, fps(k), w, BLUE)
        ax.text(i, fps(k) + 5, f"+{fps(k) - prev:.1f}", ha="center")
        prev = fps(k)
    ax.plot([5 + w / 2, 6 - w / 2], [prev, prev], color=INK2, linewidth=0.8)
    bar(ax, 6, 0, fps("fused"), w, NEUTRAL)
    ax.text(6, fps("fused") + 5, f"{fps('fused'):.1f}", ha="center", fontweight="bold")
    ref, best = fps("u2-ref"), fps("u2-buf3")
    bar(ax, 7, ref, best, w, BLUE)
    ax.text(7, best + 5, f"+{best - ref:.1f}", ha="center")
    ax.plot([7 + w / 2, 8 - w / 2], [best, best], color=INK2, linewidth=0.8)
    bar(ax, 8, 0, best, w, NEUTRAL)
    ax.text(8, best + 5, f"{best:.1f}", ha="center", fontweight="bold")
    ax.set_xticks(range(len(labels)), labels, fontsize=8.8), ax.set_ylabel("Frames per second")
    grid(ax)
    titles(fig, f"From {fps('b0'):.0f} to {fps('fused'):.0f} and {best:.0f} FPS without touching the model",
           "D-FINE-M INT8 at 1920x1088. A 1920x1080 frame in host memory goes in, boxes in host memory come out.\nEvery step returns the same detections as the CPU path on 200 test frames.", gap=0.06)
    legend(ax, [("throughput", NEUTRAL), ("gain of the step", BLUE)], loc="upper left", bbox_to_anchor=(0.0, 1.0))
    l1, l3 = rows["fused"]["lat"][0], rows["u2-buf3"]["lat"][0]
    footer(fig, f"Pipelining trades latency for throughput at full load: {l1:.1f} ms per frame one at a time, {l3:.1f} ms with three in flight. Its gain is measured in its own round,\n"
                f"against {ref:.1f} FPS for one frame at a time.")
    save(fig, "end_to_end_1920")


def int8_gain():
    lad, hi = data.ladder(), data.hires()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.8), sharey=True, gridspec_kw={"wspace": 0.08})
    fig.subplots_adjust(left=0.075, right=0.98, top=0.74, bottom=0.17)
    for ax, (model, key) in zip(axes, (("D-FINE-M", "d-int8"), ("YOLO26m", "y-int8"))):
        ax.set_xlim(-0.55, 1.55), ax.set_ylim(0, 40)
        for i, rows in enumerate((lad, hi)):
            r = next(x for x in rows if x["key"] == key)
            for m, dx, color in (("plain", -0.135, ORANGE), ("graph", 0.135, BLUE)):
                g = -data.gain(r, rows, m)
                bar(ax, i + dx, 0, g, 0.25, color)
                ax.text(i + dx, g + 0.7, f"{g:.1f}%", ha="center", fontsize=9.5)
        ax.set_xticks([0, 1], ["640x640", "1920x1088"]), ax.set_title(model)
        grid(ax)
    axes[0].set_ylabel("Latency saved by INT8, %")
    titles(fig, "INT8 pays off more at high resolution, and more inside a CUDA Graph",
           "Model-only latency INT8 saves against FP16 engines of the same round. Batch 1, TensorRT 11.5, RTX 4080 at a locked clock.", gap=0.07)
    legend(fig, [("single call", ORANGE), ("replayed as a CUDA Graph", BLUE)], loc="upper left", bbox_to_anchor=(0.012, 0.868), ncol=2)
    footer(fig, "At 640x640 some single calls run in a slower mode, which makes the single-call values less certain; the CUDA Graph values do not show it.")
    save(fig, "int8_gain")


def yolo_scores_1920():
    path = RESULTS_DIR / "R1_yolo_scores_1920.json"
    if not path.exists():
        return print("yolo_scores_1920 skipped: results/R1_yolo_scores_1920.json is missing")
    d = json.loads(path.read_text())
    cap = next(r["cap1920"] for r in data.yolo_score() if r["config"] == "int8-ultralytics")
    series = [("fp16", "FP16"), ("int8-ultralytics", "INT8, score selection quantized"), (data.D5B, "INT8, score selection in float")]
    edges = [0.1 + 0.05 * i for i in range(19)]
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 6.6), sharex=True, gridspec_kw={"hspace": 0.42})
    fig.subplots_adjust(left=0.085, right=0.975, top=0.80, bottom=0.135)
    counts = {k: [sum(a <= s < b for s in d["configs"][k]["scores"]) for a, b in zip(edges, edges[1:])] for k, _ in series}
    top = max(max(c) for c in counts.values()) * 1.12
    for ax, (k, name) in zip(axes, series):
        ax.set_xlim(0.1, 1.0), ax.set_ylim(0, top)
        for a, c in zip(edges, counts[k]):
            if c:
                bar(ax, a + 0.025, 0, c, 0.0455, ORANGE if k == "int8-ultralytics" else BLUE, radius_px=2.5)
        ax.set_title(name, fontsize=10.5)
        ax.text(1.0, 1.07, f"{d['configs'][k]['score_ge_0_5']} detections ≥ 0.5", transform=ax.transAxes, ha="right", fontsize=9.5)
        grid(ax)
    axes[1].axvline(cap, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=3)
    axes[1].text(0.358, top * 0.68, f"highest possible score {cap:.3f}", fontsize=9.5)
    axes[1].set_ylabel("Detections per 0.05 score bin"), axes[2].set_xlabel("Score")
    titles(fig, "INT8 can cut off every score of an NMS-free head",
           f"Scores of YOLO26m's detections on {d['images']} COCO val2017 images at 1088x1920, TensorRT 11.5. Scores below 0.1 are not shown.", gap=0.05)
    footer(fig, "The class scores share an INT8 range that ends just above the highest score in the first calibration image; here that image had no confident detection.\nBoth INT8 models use the same calibration and differ only in the score selection.")
    save(fig, "yolo_scores_1920")


def camera_latency():
    rows = {(r["precision"], r["config"]): r for r in data.cameras()}
    labels = [c[2] for c in data.CAMS]
    ticks = ["2 x 30 FPS,\narriving together", "2 x 30 FPS,\nhalf a period apart", "2 x 60 FPS,\narriving together", "2 x 60 FPS,\nhalf a period apart"]
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.75, bottom=0.185)
    ax.set_xlim(-0.55, 3.55), ax.set_ylim(0, 29)
    for c, dx, color in (("b1-buf3", -0.135, BLUE), ("b2-buf3", 0.135, ORANGE)):
        for i, label in enumerate(labels):
            x = rows[("int8", c)]["cams"][label]
            med, p99 = x["lat"][0], x["p99"][0]
            bar(ax, i + dx, 0, med, 0.25, color)
            ax.plot([i + dx, i + dx], [med, p99], color=INK2, linewidth=1.2, zorder=3)
            ax.plot([i + dx - 0.05, i + dx + 0.05], [p99, p99], color=INK2, linewidth=1.2, zorder=3)
            ax.text(i + dx, p99 + 0.45, f"{med:.1f}", ha="center", fontsize=9.5)
    ax.set_xticks(range(4), ticks), ax.set_ylabel("Latency per frame, ms")
    grid(ax)
    titles(fig, "Two cameras: frames processed one by one arrive sooner than in a batch of two",
           "D-FINE-M INT8 at 1920x1088, three frames or batches in flight, two 1920x1080 cameras on one RTX 4080.\nTime from the arrival of a frame to its boxes: the bar and its number are the median, the line reaches the 99th percentile.", gap=0.06)
    legend(fig, [("batch 1", BLUE), ("batch 2, waits for the other camera", ORANGE)], loc="upper left", bbox_to_anchor=(0.012, 0.848), ncol=2)
    f1, f2 = rows[("int8", "b1-buf3")]["fps"][0], rows[("int8", "b2-buf3")]["fps"][0]
    footer(fig, f"Batch 2 does not raise the limit either: {f1:.0f} frames per second in total with batch 1, {f2:.0f} with batch 2.")
    save(fig, "camera_latency")


FIGURES = {f.__name__: f for f in (ladder_640, end_to_end_1920, int8_gain, yolo_scores_1920, camera_latency)}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
