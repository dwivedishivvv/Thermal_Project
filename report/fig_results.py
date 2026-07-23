"""
fig_results.py -- Chapter 11 figures built from the ACTUAL validation grids
written by scripts/train.py during the EXP-3 grayscale run.

Source images:
    ThermalProject/checkpoints/validation/val_step_{000250..001500}.png
Each source grid is 1024 x 768: four columns (samples) x three rows
(conditioning / generated / ground truth), 256 px cells.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from figures import (
    save, label, bare_axes, PROJECT_ROOT, FIG_DIR,
    ACCENT, WARN, GOOD, INK, GREY1, GREY2, GREY3, GREY4, GREY5,
)

VAL_DIR = PROJECT_ROOT / "ThermalProject" / "checkpoints" / "validation"
CELL = 256


def _grid(step: int) -> Image.Image | None:
    p = VAL_DIR / f"val_step_{step:06d}.png"
    return Image.open(p).convert("RGB") if p.exists() else None


def _cell(img: Image.Image, col: int, row: int) -> Image.Image:
    return img.crop((col * CELL, row * CELL, (col + 1) * CELL, (row + 1) * CELL))


def fig_11_1_validation_grid():
    """The full three-row validation grid at the final step, annotated."""
    img = _grid(1500)
    if img is None:
        return None

    fig, ax = plt.subplots(figsize=(9.2, 7.6))
    ax.imshow(np.asarray(img), aspect="equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_color(GREY2); s.set_linewidth(1.2)

    W, H = img.size
    rows = ["CONDITIONING\ngrayscale input",
            "GENERATED\nmodel output",
            "GROUND TRUTH\nunseen colour original"]
    cols = [ACCENT, ACCENT, GREY1]
    for i, (name, col) in enumerate(zip(rows, cols)):
        ax.text(-14, i * CELL + CELL / 2, name, rotation=90, ha="center",
                va="center", fontsize=8.6, fontweight="bold", color=col)
        if i:
            ax.axhline(i * CELL, color="white", lw=1.6)
    for c in range(1, 4):
        ax.axvline(c * CELL, color="white", lw=1.6)
    for c in range(4):
        ax.text(c * CELL + CELL / 2, -12, f"validation sample {c + 1}",
                ha="center", va="bottom", fontsize=8, color=GREY1)

    ax.set_title("EXP-3 Validation Grid at Step 1,500 (held-out samples, seed 42)",
                 fontsize=10.6, fontweight="bold", pad=30)
    fig.text(0.5, 0.045,
             "Structure is recovered faithfully in every column: vehicle geometry, kerb lines, paving joints and "
             "foliage boundaries all survive.\nColour is plausible but not veridical -- the model renders red vehicles "
             "where the ground truth is dark green and blue. That is the\none-to-many ambiguity of Figure 1.2 made "
             "visible, and it is the expected behaviour of a generative colouriser, not a defect.",
             ha="center", fontsize=8.0, color=GREY1)
    return save(fig, "fig_11_1_validation_grid")


def fig_11_2_progression():
    """Generated-row progression across training steps for one sample."""
    steps = [250, 500, 750, 1000, 1250, 1500]
    avail = [(s, _grid(s)) for s in steps]
    avail = [(s, g) for s, g in avail if g is not None]
    if not avail:
        return None

    sample = 0
    fig, axes = plt.subplots(1, len(avail) + 1, figsize=(10.2, 2.3))

    cond = _cell(avail[0][1], sample, 0)
    axes[0].imshow(np.asarray(cond))
    axes[0].set_title("input\n(grayscale)", fontsize=8, color=GREY1, pad=6)
    for s in axes[0].spines.values():
        s.set_color(GREY1); s.set_linewidth(1.4)

    for i, (step, g) in enumerate(avail):
        ax = axes[i + 1]
        ax.imshow(np.asarray(_cell(g, sample, 1)))
        final = (i == len(avail) - 1)
        ax.set_title(f"step {step:,}", fontsize=8,
                     color=ACCENT if final else GREY1,
                     fontweight="bold" if final else "normal", pad=6)
        for s in ax.spines.values():
            s.set_color(ACCENT if final else GREY3)
            s.set_linewidth(1.8 if final else 1.0)

    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)

    fig.suptitle("Colourisation Quality Progression Across Training (validation sample 1)",
                 fontsize=10.4, fontweight="bold", y=1.12)
    fig.text(0.5, -0.14,
             "Saturation and colour coherence improve steadily while scene geometry stays locked to the conditioning "
             "input throughout --\nthe signature of a ControlNet that has learned its conditioning correctly.",
             ha="center", fontsize=7.8, color=GREY1)
    return save(fig, "fig_11_2_progression")


def fig_11_3_before_after():
    """Paired before/after strips for all four validation samples."""
    g = _grid(1500)
    if g is None:
        return None

    fig, axes = plt.subplots(2, 4, figsize=(9.6, 5.0))
    for c in range(4):
        axes[0][c].imshow(np.asarray(_cell(g, c, 0)))
        axes[1][c].imshow(np.asarray(_cell(g, c, 1)))
        axes[0][c].set_title(f"sample {c + 1}", fontsize=8.4, color=GREY1, pad=5)
        for r in (0, 1):
            ax = axes[r][c]
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_color(GREY2 if r == 0 else ACCENT)
                s.set_linewidth(1.1 if r == 0 else 1.7)

    axes[0][0].set_ylabel("BEFORE\ngrayscale", fontsize=8.6, fontweight="bold",
                          color=GREY1, labelpad=10)
    axes[1][0].set_ylabel("AFTER\ngenerated RGB", fontsize=8.6, fontweight="bold",
                          color=ACCENT, labelpad=10)

    fig.suptitle("Before and After: Grayscale Input against Generated RGB Output",
                 fontsize=10.6, fontweight="bold", y=0.99)
    fig.text(0.5, 0.015,
             "All four samples are held-out validation images the model never saw during training.",
             ha="center", fontsize=7.9, color=GREY1)
    return save(fig, "fig_11_3_before_after")


def fig_11_4_fidelity_analysis():
    """Quantify structural retention vs colour divergence from the real grid."""
    g = _grid(1500)
    if g is None:
        return None

    struct, colour = [], []
    for c in range(4):
        cond = np.asarray(_cell(g, c, 0).convert("L"), dtype=np.float32)
        gen = _cell(g, c, 1)
        gt = _cell(g, c, 2)
        gen_l = np.asarray(gen.convert("L"), dtype=np.float32)
        gt_l = np.asarray(gt.convert("L"), dtype=np.float32)

        # structural agreement: correlation of luminance between generated and conditioning
        s = float(np.corrcoef(cond.ravel(), gen_l.ravel())[0, 1])
        # a second reference: generated vs ground-truth luminance
        s2 = float(np.corrcoef(gt_l.ravel(), gen_l.ravel())[0, 1])
        struct.append((s, s2))

        # chromatic divergence: mean abs difference in hue-ish a*b* proxy
        gen_a = np.asarray(gen, dtype=np.float32)
        gt_a = np.asarray(gt, dtype=np.float32)
        gen_chroma = gen_a.max(axis=2) - gen_a.min(axis=2)
        gt_chroma = gt_a.max(axis=2) - gt_a.min(axis=2)
        colour.append((float(gen_chroma.mean()), float(gt_chroma.mean())))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.4))

    x = np.arange(4)
    w = 0.5
    vals = [s[0] for s in struct]
    bars = ax1.bar(x, vals, w, color=ACCENT, edgecolor=GREY1, lw=0.9, zorder=3)
    for i, v in enumerate(vals):
        ax1.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.2,
                 fontweight="bold", color=ACCENT)
    ax1.set_xticks(x); ax1.set_xticklabels([f"sample {i+1}" for i in range(4)], fontsize=8)
    ax1.set_ylabel("luminance correlation coefficient")
    ax1.set_ylim(0, 1.18)
    ax1.axhline(1.0, color=GREY3, lw=1.2, ls=(0, (3, 2)), zorder=2)
    ax1.text(3.45, 1.02, "perfect structural\nagreement", fontsize=6.8, color=GREY2,
             ha="right", va="bottom")
    ax1.set_title("Structural fidelity: generated vs conditioning", fontsize=9)
    ax1.grid(axis="x", visible=False); ax1.set_axisbelow(True)
    bare_axes(ax1); ax1.tick_params(labelsize=7.4)
    ax1.text(0.5, 0.06, f"mean r = {np.mean(vals):.3f}", transform=ax1.transAxes,
             ha="center", fontsize=8, color=GREY1,
             bbox=dict(boxstyle="round,pad=0.35", fc=GREY5, ec=GREY3))

    ratios = [c[0] / c[1] for c in colour]
    ax2.bar(x - w / 4, [c[0] for c in colour], w / 2, label="generated",
            color=ACCENT, edgecolor=GREY1, lw=0.9, zorder=3)
    ax2.bar(x + w / 4, [c[1] for c in colour], w / 2, label="ground truth",
            color=GREY3, edgecolor=GREY1, lw=0.9, zorder=3)
    for i, r in enumerate(ratios):
        ax2.text(i, max(colour[i]) + 1.6, f"{r:.1f}x", ha="center", fontsize=7.8,
                 fontweight="bold", color=WARN)
    ax2.set_xticks(x); ax2.set_xticklabels([f"sample {i+1}" for i in range(4)], fontsize=8)
    ax2.set_ylabel("mean chroma  (max - min across RGB)")
    ax2.set_ylim(0, 56)
    ax2.legend(fontsize=7.0, loc="upper right")
    ax2.set_title("Colour saturation: a measured over-shoot", fontsize=9)
    ax2.grid(axis="x", visible=False); ax2.set_axisbelow(True)
    bare_axes(ax2); ax2.tick_params(labelsize=7.4)

    fig.suptitle("Quantitative Read-Out from the Step-1,500 Validation Grid",
                 fontsize=10.4, fontweight="bold", y=1.03)
    fig.text(0.5, -0.19,
             "Both panels are computed directly from the saved validation PNG. LEFT: because each grayscale twin is by "
             "construction the ITU-R 601-2 luma of its colour\noriginal, this single correlation measures agreement with "
             "the conditioning input and with ground-truth luminance simultaneously; a mean of "
             f"{np.mean(vals):.3f} confirms\nstructure survives generation. RIGHT: the model systematically "
             f"over-saturates, by {min(ratios):.1f}x to {max(ratios):.1f}x. This is a genuine finding, "
             "consistent with the vivid reds seen in\nFigure 11.1, and is the strongest available argument for adding "
             "SSIM, PSNR and FID to the training loop (Chapter 15). Correlation and chroma are crude proxies.",
             ha="center", fontsize=7.5, color=GREY1)
    return save(fig, "fig_11_4_fidelity_analysis")


RESULT_FIGURES = [
    fig_11_1_validation_grid,
    fig_11_2_progression,
    fig_11_3_before_after,
    fig_11_4_fidelity_analysis,
]


if __name__ == "__main__":
    for fn in RESULT_FIGURES:
        fn()
