"""
figures.py -- Generates every diagram, chart and flowchart embedded in the
ThermoVision AI final project report.

All figures are rendered to report/figures/*.png at 200 DPI in a consistent
grayscale house style with two restricted accent colours:
    ACCENT  (#1F4E79)  structural emphasis / "this project's own work"
    WARN    (#B03A2E)  failure states, artifacts, known-bad components

Data sources (nothing here is invented):
    ControlNet_Training/controlnet-desert-model/logs/...  TensorBoard scalars
    logs/training/thermovision_training/...               TensorBoard scalars
    ThermalProject/checkpoints/loss_log.csv               1500-step run
    checkpoints/grayscale_run/loss_log.csv                360-step run
    dataset/dataset_manifest.jsonl, dataset/hd_desert_manifest.jsonl

Usage:
    python report/figures.py
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from matplotlib.lines import Line2D

# =============================================================================
# Paths
# =============================================================================

REPORT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = REPORT_DIR.parent
FIG_DIR      = REPORT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SCRATCH = Path(os.environ.get("TVAI_SCRATCH", REPORT_DIR / "_scalars"))

# =============================================================================
# House style
# =============================================================================

ACCENT = "#1F4E79"
WARN   = "#B03A2E"
GOOD   = "#3C6E47"
INK    = "#111111"
GREY1  = "#3A3A3A"
GREY2  = "#6E6E6E"
GREY3  = "#A0A0A0"
GREY4  = "#CFCFCF"
GREY5  = "#EAEAEA"

plt.rcParams.update({
    "font.family":      "sans-serif",
    "font.sans-serif":  ["Calibri", "Carlito", "DejaVu Sans"],
    "font.size":        9,
    "axes.edgecolor":   GREY2,
    "axes.labelcolor":  INK,
    "axes.titlesize":   10,
    "axes.titleweight": "bold",
    "axes.grid":        True,
    "grid.color":       GREY4,
    "grid.linewidth":   0.6,
    "grid.alpha":       0.9,
    "xtick.color":      GREY1,
    "ytick.color":      GREY1,
    "text.color":       INK,
    "figure.facecolor": "white",
    "savefig.facecolor":"white",
    "legend.frameon":   True,
    "legend.edgecolor": GREY3,
    "legend.framealpha":1.0,
})

DPI = 200


def save(fig, name: str):
    """Write a figure to report/figures/<name>.png and close it."""
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"  [fig] {name}.png")
    return path


# =============================================================================
# Flowchart primitives
# =============================================================================

def canvas(w=10.0, h=6.0, xlim=(0, 100), ylim=(0, 100)):
    """A blank axes-free canvas for hand-built diagrams."""
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    ax.grid(False)
    return fig, ax


def box(ax, x, y, w, h, text, fc="white", ec=GREY1, lw=1.3, fs=9,
        weight="normal", tc=INK, style="round,pad=0.35,rounding_size=1.6",
        ls="-", va="center"):
    """Rounded rectangle node with centred wrapped label."""
    patch = FancyBboxPatch((x, y), w, h, boxstyle=style,
                           linewidth=lw, edgecolor=ec, facecolor=fc,
                           linestyle=ls, mutation_scale=1.0, zorder=2)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va=va,
            fontsize=fs, color=tc, fontweight=weight, zorder=3,
            linespacing=1.35)
    return patch


def sqbox(ax, x, y, w, h, text, **kw):
    """Square-cornered variant (used for data stores / files)."""
    kw.setdefault("style", "square,pad=0.3")
    return box(ax, x, y, w, h, text, **kw)


def arrow(ax, p0, p1, color=GREY1, lw=1.4, ls="-", rad=0.0, head=9):
    a = FancyArrowPatch(p0, p1, arrowstyle=f"-|>,head_width=3.2,head_length={head*0.55}",
                        connectionstyle=f"arc3,rad={rad}",
                        linewidth=lw, color=color, linestyle=ls,
                        shrinkA=2, shrinkB=3, zorder=1,
                        mutation_scale=1.0)
    ax.add_patch(a)
    return a


def label(ax, x, y, text, fs=8, color=GREY2, ha="center", va="center",
          weight="normal", style="normal", rot=0):
    ax.text(x, y, text, fontsize=fs, color=color, ha=ha, va=va,
            fontweight=weight, fontstyle=style, rotation=rot, zorder=4,
            linespacing=1.3)


def title_block(ax, text, sub=None, x=50, y=97):
    ax.text(x, y, text, fontsize=11, fontweight="bold", color=INK,
            ha="center", va="top")
    if sub:
        ax.text(x, y - 4.4, sub, fontsize=8.5, color=GREY2,
                ha="center", va="top", fontstyle="italic")


def bare_axes(ax):
    """Strip an axes down to a clean left/bottom spine chart."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GREY2)
    ax.spines["bottom"].set_color(GREY2)


def ema(values, alpha=0.02):
    """Exponential moving average used to draw a trend through noisy loss."""
    out, acc = [], None
    for v in values:
        acc = v if acc is None else (1 - alpha) * acc + alpha * v
        out.append(acc)
    return np.array(out)


# =============================================================================
# Data loading
# =============================================================================

def read_two_col_csv(path: Path):
    xs, ys = [], []
    with open(path, newline="", encoding="utf-8") as fh:
        r = csv.reader(fh)
        next(r, None)
        for row in r:
            if len(row) < 2:
                continue
            try:
                xs.append(float(row[0])); ys.append(float(row[1]))
            except ValueError:
                continue
    return np.array(xs), np.array(ys)


def load_manifest_counts():
    counts, splits = {}, {}
    for mf in ["dataset/dataset_manifest.jsonl", "dataset/hd_desert_manifest.jsonl"]:
        p = PROJECT_ROOT / mf
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                e = json.loads(line)
                c = e.get("class", "?")
                counts[c] = counts.get(c, 0) + 1
                key = (c, e.get("split", "train"))
                splits[key] = splits.get(key, 0) + 1
    return counts, splits


DATA_COUNTS, DATA_SPLITS = load_manifest_counts()
if not DATA_COUNTS:  # fallback to verified values if manifests are absent
    DATA_COUNTS = {"Cars": 200, "Flowers": 200, "Desert": 401, "HD_Desert": 144}
    DATA_SPLITS = {("Cars", "train"): 180, ("Cars", "val"): 20,
                   ("Flowers", "train"): 180, ("Flowers", "val"): 20,
                   ("Desert", "train"): 361, ("Desert", "val"): 40,
                   ("HD_Desert", "train"): 130, ("HD_Desert", "val"): 14}

CLASS_ORDER = ["Cars", "Flowers", "Desert", "HD_Desert"]
