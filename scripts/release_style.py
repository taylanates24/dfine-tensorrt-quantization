"""R1: the look shared by the release figures (release_figures.py; f1920c_figures.py uses the same colours).

Colours are the first slots of a palette checked for colour-blind readers: blue, orange, aqua, in this order, pairwise
distinguishable on white. A colour keeps its meaning inside a figure, text is never coloured, values are printed next to
the marks, so no figure depends on colour alone.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch

from common import ROOT

SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, NEUTRAL = "#257de0", "#f47230", "#00b894", "#8c8c8c"
FIGURES = ROOT / "docs" / "figures"
DPI = 160

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 9.5, "svg.hashsalt": "release",
    "legend.frameon": False, "legend.fontsize": 9.5})


def bar(ax, pos, lo, hi, width, color, horizontal=False, radius_px=4, **kw):
    """A bar from lo to hi, square at lo and rounded at hi. Call after the axis limits are set."""
    inv = ax.transData.inverted()
    (x0, y0), (x1, y1) = inv.transform([(0, 0), (radius_px * DPI / 100, radius_px * DPI / 100)])
    rx, ry = abs(x1 - x0), abs(y1 - y0)
    a, b = pos - width / 2, pos + width / 2
    rv, rp = (rx, ry) if horizontal else (ry, rx)  # radius along the value axis and along the position axis
    rv, rp = min(rv, abs(hi - lo)), min(rp, width / 2)
    s = 1 if hi >= lo else -1
    pts = [(a, lo), (a, hi - s * rv), (a, hi), (a + rp, hi), (b - rp, hi), (b, hi), (b, hi - s * rv), (b, lo), (a, lo)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
    if horizontal:
        pts = [(y, x) for x, y in pts]
    ax.add_patch(PathPatch(Path(pts, codes), facecolor=color, edgecolor="none", zorder=2, **kw))


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def legend(fig_or_ax, items, **kw):
    """items: (label, colour)."""
    h = [plt.Line2D([], [], marker="s", markersize=8, linestyle="none", color=c) for _, c in items]
    return fig_or_ax.legend(h, [x for x, _ in items], handletextpad=0.3, columnspacing=1.6, **kw)


def titles(fig, title, subtitle, x=0.02, top=0.975, gap=0.055):
    fig.text(x, top, title, fontsize=13.5, fontweight="bold", va="top")
    fig.text(x, top - gap, subtitle, fontsize=9.5, color=INK2, va="top", linespacing=1.4)


def footer(fig, text, x=0.02, y=0.015):
    fig.text(x, y, text, fontsize=8, color=INK2, va="bottom", linespacing=1.4)


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=DPI, metadata={"Date": None} if ext == "svg" else {"Software": None})
    plt.close(fig)
    print(f"docs/figures/{name}.png, .svg")
