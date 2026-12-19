"""Figures of the 1920x1088 accuracy results (part 2 of the write-up), from results/ through scripts/f1920c_report.py.

  f1920_before_after             val2017 mAP at 1920x1088 before and after the adaptation, the 640 model at 640 as reference
  f1920_precision                mAP of the adapted model in TensorRT: FP32, FP16, INT8
  f1920_int8_loss_vs_640         points INT8 loses against FP16, at 640x640 and at 1920x1088
  f1920_preprocessing_paths      mAP by pre-processing path, FP16 and INT8

Written to docs/figures/ as PNG and SVG in the look of the release figures (release_style.py). A figure whose
measurements are missing is skipped with a message. All images are COCO val2017 enlarged to 1920x1088; the figures
say so, because the model was not trained or tested on real high-resolution images.
"""

from f1920c_report import groups, jsonl
from release_style import BLUE, GRID, INK, INK2, ORANGE, SURFACE, bar, footer, grid, legend, plt, titles
from release_style import save as save_figure

NOTE = "COCO val2017, 5000 images enlarged to 1920x1088."


def frame(title, subtitle, rows, xlabel, xmax, note):
    h = 1.75 + 0.52 * rows
    fig, ax = plt.subplots(figsize=(8.4, h))
    fig.subplots_adjust(left=0.30, right=0.95, top=1 - 0.78 / h, bottom=0.82 / h)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, xmax)
    ax.set_xlabel(xlabel)
    grid(ax, "x")
    titles(fig, title, subtitle, top=1 - 0.08 / h, gap=0.30 / h)
    footer(fig, note)
    return fig, ax


def labels_left(ax, y, labels):
    ax.set_yticks(y, labels, fontsize=11, color=INK)


def bars(ax, labels, values, text, color=BLUE, height=0.42):
    y = list(range(len(values)))[::-1]
    ax.set_ylim(-0.6, len(values) - 0.4)
    for i, v, t in zip(y, values, text):
        bar(ax, i, 0, v, height, color, horizontal=True)
        ax.annotate(t, (v, i), xytext=(6, 0), textcoords="offset points", va="center", fontsize=11, color=INK)
    labels_left(ax, y, labels)


def need(name, *rows):
    if any(r is None for r in rows):
        print(f"{name}: measurements missing, skipped")
        return False
    return True


def main():
    g640, _, g1920 = (dict(rows) for _, rows in groups())
    before = next(r for r in jsonl("F1920a.jsonl") if "before" in r["note"])
    after = g1920["PyTorch FP32"]
    ref = [r for r in jsonl("D0.jsonl") if r.get("map50_95") is not None and r["model"] == "dfine-m" and "_torch" in r["run_id"]][-1]
    fig, ax = frame("Adapting D-FINE-M to 1920x1088", "mAP50-95 at 1920x1088, PyTorch FP32", 2, "mAP50-95", 0.65,
                    NOTE + " Weights: COCO (640) and fine-tuned on enlarged COCO train2017.")
    bars(ax, ["Trained at 640", "Adapted to 1920x1088"], [before["map50_95"], after["map50_95"]],
         [f"{before['map50_95']:.3f}", ""])
    ax.annotate(f"{after['map50_95']:.3f}", (after["map50_95"], 0), xytext=(-8, 0), textcoords="offset points", ha="right", va="center",
                fontsize=11, color=SURFACE, fontweight="bold")  # inside: the reference line is just right of the bar
    ax.axvline(ref["map50_95"], color=INK2, linewidth=1.5, dashes=(6, 4))
    ax.annotate(f"640 model at 640x640: {ref['map50_95']:.3f}", (ref["map50_95"], 1.0), xytext=(-6, 0), textcoords="offset points",
                ha="right", va="center", fontsize=9.5, color=INK2)
    save_figure(fig, "f1920_before_after")

    three = [g1920[f"TensorRT {p}"] for p in ("FP32", "FP16", "INT8")]
    if need("f1920_precision", *three):
        fig, ax = frame("Adapted D-FINE-M in TensorRT", "mAP50-95 at 1920x1088 by precision", 3, "mAP50-95", 0.6,
                        NOTE + " INT8: encoder and decoder quantized, backbone and attention FP16.")
        bars(ax, ["FP32", "FP16", "INT8"], [r["map50_95"] for r in three], [f"{r['map50_95']:.4f}" for r in three])
        save_figure(fig, "f1920_precision")
        loss = [100 * (g["TensorRT FP16"]["map50_95"] - g["TensorRT INT8"]["map50_95"]) for g in (g640, g1920)]
        fig, ax = frame("INT8 accuracy loss", "mAP50-95 points lost by INT8 against FP16, same quantization recipe", 2, "points (mAP x 100)",
                        max(1.0, 1.35 * max(loss)), "COCO val2017, 5000 images; enlarged to 1920x1088 for the second bar.")
        bars(ax, ["640x640", "1920x1088, adapted"], loss, [f"{v:.2f}" for v in loss])
        save_figure(fig, "f1920_int8_loss_vs_640")

    paths = {(r["precision"], r["path"]): r for r in jsonl("F1920c_paths.jsonl")}
    keys = [(p, k) for p in ("fp16", "int8") for k in ("pil", "opencv", "gpu")]
    if need("f1920_preprocessing_paths", *(paths.get(k) for k in keys)):
        fig, ax = frame("Accuracy by pre-processing path", "mAP50-95 at 1920x1088, same 1920x1080 input frame", 4, "mAP50-95", 0.6,
                        NOTE.replace("enlarged to 1920x1088", "enlarged to 1920x1080 frames, then resized to 1920x1088 by each path"))
        ax.set_ylim(-0.6, 2.6)
        for p, color, off in (("fp16", BLUE, 0.17), ("int8", ORANGE, -0.17)):
            for i, k in zip((2, 1, 0), ("pil", "opencv", "gpu")):
                v = paths[(p, k)]["map50_95"]
                bar(ax, i + off, 0, v, 0.30, color, horizontal=True)
                ax.annotate(f"{v:.4f}", (v, i + off), xytext=(6, 0), textcoords="offset points", va="center", fontsize=10)
        labels_left(ax, (2, 1, 0), ["PIL (CPU)", "OpenCV (CPU)", "CUDA kernel (GPU)"])
        legend(fig, [("FP16", BLUE), ("INT8", ORANGE)], loc="upper right", bbox_to_anchor=(0.96, 0.93), ncols=2)
        save_figure(fig, "f1920_preprocessing_paths")


if __name__ == "__main__":
    main()
