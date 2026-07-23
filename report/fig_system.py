"""
fig_system.py -- Chapter 3 (Dataset), Chapter 4 (System Architecture) and
Chapter 5 (Methodology) figures for the ThermoVision AI report.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

from figures import (
    canvas, box, arrow, label, title_block, save, bare_axes,
    ACCENT, WARN, GOOD, INK, GREY1, GREY2, GREY3, GREY4, GREY5,
    DATA_COUNTS, DATA_SPLITS, CLASS_ORDER,
)


# =============================================================================
# CHAPTER 3 -- Dataset
# =============================================================================

def fig_3_1_class_sizes():
    """Bar chart of pair counts per dataset class (from the manifests)."""
    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    names = [c for c in CLASS_ORDER if c in DATA_COUNTS]
    vals = [DATA_COUNTS[c] for c in names]
    colors = [GREY3, GREY3, GREY3, ACCENT]

    bars = ax.bar(names, vals, color=colors[:len(names)], edgecolor=GREY1,
                  linewidth=1.1, width=0.6, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 8, f"{v}", ha="center",
                va="bottom", fontsize=9.5, fontweight="bold", color=INK, zorder=4)

    ax.set_ylabel("Matched image pairs")
    ax.set_ylim(0, max(vals) * 1.20)
    ax.set_title("Dataset Class Sizes (verified pair counts from the JSONL manifests)")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    bare_axes(ax)
    ax.text(0.99, 0.94, f"Total: {sum(vals)} pairs", transform=ax.transAxes,
            ha="right", va="top", fontsize=8.6, color=GREY1,
            bbox=dict(boxstyle="round,pad=0.4", fc=GREY5, ec=GREY3))
    ax.text(0.99, 0.80, "HD_Desert (accent) is the\nnew high-resolution class",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.8, color=ACCENT)
    return save(fig, "fig_3_1_class_sizes")


def fig_3_2_split():
    """Stacked bar of the seeded, stratified 90/10 train/val split."""
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    names = [c for c in CLASS_ORDER if c in DATA_COUNTS]
    tr = [DATA_SPLITS.get((c, "train"), 0) for c in names]
    va = [DATA_SPLITS.get((c, "val"), 0) for c in names]

    b1 = ax.bar(names, tr, color=GREY3, edgecolor=GREY1, lw=1.1, width=0.58,
                label="train", zorder=3)
    b2 = ax.bar(names, va, bottom=tr, color=ACCENT, edgecolor=GREY1, lw=1.1,
                width=0.58, label="validation", zorder=3)

    for i, c in enumerate(names):
        ax.text(i, tr[i] / 2, f"{tr[i]}", ha="center", va="center", fontsize=9,
                color="white", fontweight="bold", zorder=4)
        ax.text(i, tr[i] + va[i] + 7, f"{va[i]} val", ha="center", va="bottom",
                fontsize=8.2, color=ACCENT, fontweight="bold", zorder=4)

    ax.set_ylabel("Image pairs")
    ax.set_ylim(0, max(np.array(tr) + np.array(va)) * 1.22)
    ax.set_title("Seeded Stratified 90 / 10 Train-Validation Split (seed = 42)")
    ax.legend(loc="upper left", fontsize=8.4)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    bare_axes(ax)
    return save(fig, "fig_3_2_split")


def fig_3_3_resolution():
    """Native source resolution per class, log scale in megapixels."""
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    names = ["Flowers\n128 x 128", "Cars\n~512 x 512", "Desert\n~1024 x 768", "HD_Desert\n~4060 x 3045"]
    mp = [0.016, 0.26, 0.79, 12.36]
    colors = [GREY4, GREY3, GREY2, ACCENT]

    bars = ax.barh(names, mp, color=colors, edgecolor=GREY1, lw=1.1, height=0.55, zorder=3)
    for b, v in zip(bars, mp):
        ax.text(v * 1.15, b.get_y() + b.get_height() / 2, f"{v:g} MP",
                va="center", fontsize=8.8, fontweight="bold", color=INK, zorder=4)

    ax.set_xscale("log")
    ax.set_xlabel("Native source resolution (megapixels, log scale)")
    ax.set_xlim(0.008, 60)
    ax.axvline(0.26, color=WARN, lw=1.3, ls=(0, (4, 3)), zorder=2)
    ax.text(0.28, -0.62, "512 x 512 training\nresolution (0.26 MP)", fontsize=7.6,
            color=WARN, va="bottom")
    ax.set_title("Native Source Resolution by Class")
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    bare_axes(ax)
    ax.text(0.985, 0.10, "Classes below the dashed line are upsampled to reach 512x512;\n"
                         "HD_Desert is downsampled, retaining genuine detail.",
            transform=ax.transAxes, ha="right", fontsize=7.6, color=GREY1)
    return save(fig, "fig_3_3_resolution")


def fig_3_4_prep_pipeline():
    """The dataset preparation and verification pipeline."""
    fig, ax = canvas(10.2, 5.6)
    title_block(ax, "Dataset Preparation and Verification Pipeline",
                "Four heterogeneous sources are normalised behind one manifest schema the trainer never special-cases")

    box(ax, 2, 76, 19, 15, "RAW SOURCES\nCars (.bmp)\nFlowers (.png)\nDesert (.jpg)\nHD_Desert (.jpg)",
        fc=GREY4, ec=GREY1, fs=7.6)
    box(ax, 26, 76, 20, 15, "CONTENT-HASH\nDEDUPLICATION\nSHA-256 streamed;\ntidier filename wins",
        fc="white", ec=GREY1, fs=7.6)
    box(ax, 51, 76, 21, 15, "TWO-PASS\nSEQUENTIAL RENAME\nstage under .__staged_\nthen commit 0001..NNNN",
        fc="white", ec=ACCENT, lw=1.5, fs=7.6)
    box(ax, 77, 76, 21, 15, "GRAYSCALE TWIN\nITU-R 601-2 luma;\nEXIF orientation baked;\nlossless where possible",
        fc="white", ec=GREY1, fs=7.6)
    for x0, x1 in [(21, 25.6), (46, 50.6), (72, 76.6)]:
        arrow(ax, (x0, 83.5), (x1, 83.5), color=GREY1)

    box(ax, 51, 55, 21, 14, "VERIFICATION PASS\n1:1 filename match\n+ identical resolution",
        fc="#EAF2EA", ec=GOOD, lw=1.6, fs=7.7)
    arrow(ax, (87.5, 76), (72, 69), color=GREY1, rad=0.2)
    label(ax, 92, 66, "144 / 144\nmatched", fs=7.5, color=GOOD, weight="bold")

    box(ax, 26, 55, 20, 14, "PAIRED SPATIAL\nTRANSFORM\ncentre-crop then\nLANCZOS to 512x512",
        fc="white", ec=ACCENT, lw=1.5, fs=7.6)
    arrow(ax, (51, 62), (46.4, 62), color=GREY1)
    label(ax, 36, 51, "identical crop window applied to\nBOTH images -> alignment by construction",
          fs=7.2, color=ACCENT, style="italic")

    box(ax, 2, 33, 20, 14, "HEURISTIC CAPTION\nHSV statistics of sky\n(top 40%) and ground\n(bottom 60%) regions",
        fc="white", ec=GREY1, fs=7.5)
    arrow(ax, (26, 62), (12, 47), color=GREY1, rad=0.2)

    box(ax, 26, 33, 20, 14, "STRATIFIED SPLIT\n90 / 10 per class,\nseeded (42) so runs\nare reproducible",
        fc="white", ec=GREY1, fs=7.5)
    arrow(ax, (22, 40), (25.6, 40), color=GREY1)

    box(ax, 51, 30, 47, 17,
        "UNIFIED MANIFEST  (JSON Lines, one object per pair)\n\n"
        "{ conditioning_image, image, caption, class, stem, split }\n\n"
        "portable relative paths -> identical file runs on Windows and Colab",
        fc="#EAF0F6", ec=ACCENT, lw=1.9, fs=7.9)
    arrow(ax, (46, 40), (50.6, 40), color=ACCENT, lw=1.6)

    box(ax, 30, 8, 40, 13, "scripts/train.py  --manifest <path>\n\n"
                           "The trainer reads only this schema and is agnostic to\n"
                           "which source any given pair came from.",
        fc="white", ec=GREY1, lw=1.4, fs=7.8)
    arrow(ax, (74, 30), (60, 21), color=ACCENT, lw=1.6, rad=0.15)
    return save(fig, "fig_3_4_prep_pipeline")


def fig_3_5_normalisation():
    """The two different normalisation ranges and why they must not be confused."""
    fig, ax = canvas(10.2, 3.2)
    title_block(ax, "Dual Normalisation Ranges: A Silent-Failure Hazard",
                "The conditioning branch and the target branch require different input ranges")

    box(ax, 4, 52, 24, 26, "CONDITIONING IMAGE\n(greyscale / thermal)\n\n"
                           "np.array / 255.0\nrange  [0, 1]",
        fc="#EAF0F6", ec=ACCENT, lw=1.7, fs=8.2)
    arrow(ax, (28, 65), (38, 65), color=ACCENT, lw=1.5)
    box(ax, 38, 52, 24, 26, "ControlNet\nconditioning input", fc="white", ec=GREY1, fs=8.2)

    box(ax, 4, 16, 24, 26, "TARGET IMAGE\n(colour ground truth)\n\n"
                           "np.array / 127.5 - 1.0\nrange  [-1, 1]",
        fc=GREY5, ec=GREY1, lw=1.5, fs=8.2)
    arrow(ax, (28, 29), (38, 29), color=GREY1, lw=1.5)
    box(ax, 38, 16, 24, 26, "VAE encoder\n(latent target)", fc="white", ec=GREY1, fs=8.2)

    box(ax, 68, 26, 30, 42,
        "Getting this wrong does not raise\nan exception. The model still trains,\n"
        "the loss curve still looks healthy,\nand output quality silently degrades.\n\n"
        "It is checked explicitly in the\nDataset.__getitem__ of both\ntraining scripts.",
        fc="#F6EAEA", ec=WARN, lw=1.6, fs=8.0)
    return save(fig, "fig_3_5_normalisation")


# =============================================================================
# CHAPTER 4 -- System architecture
# =============================================================================

def fig_4_1_system_architecture():
    """End-to-end pipeline: dataset -> ... -> frontend."""
    fig, ax = canvas(8.6, 9.8)
    title_block(ax, "ThermoVision AI: End-to-End System Architecture",
                "The offline training path and the online serving path meet at a single checkpoint artefact",
                y=99.5)

    stages = [
        ("RAW DATASET", "Cars 200 | Flowers 200 | Desert 401 | HD_Desert 144", GREY4, GREY1),
        ("PAIRING + VERIFICATION", "dedupe, rename, grayscale twin, 1:1 + resolution check", "white", GREY1),
        ("MANIFEST (JSONL)", "{conditioning_image, image, caption, class, stem, split}", "#EAF0F6", ACCENT),
        ("TRAINING", "ControlNet (trainable) + LoRA (trainable) | VAE, CLIP, UNet frozen", "white", ACCENT),
        ("CHECKPOINT", "controlnet/ 1.4 GB  +  lora/ 6.2 MB  -- independently resumable", "#EAF0F6", ACCENT),
        ("INFERENCE PIPELINE", "LoRA merged, DDPM swapped for UniPC, 50 steps", "white", GREY1),
        ("FastAPI BACKEND", "async load, health gating, best-of-N seed selection", "white", GREY1),
        ("WEB FRONTEND", "drag-and-drop upload, before/after comparison slider", "white", GREY1),
        ("GENERATED RGB OUTPUT", "512 x 512 PNG + generation metadata headers", GREY4, GREY1),
    ]
    top, h, gap = 82.0, 7.2, 2.3
    for i, (name, sub, fc, ec) in enumerate(stages):
        y = top - i * (h + gap)
        lw = 1.9 if ec == ACCENT else 1.3
        box(ax, 14, y, 72, h, "", fc=fc, ec=ec, lw=lw)
        label(ax, 50, y + h * 0.66, name, fs=9.0, weight="bold",
              color=ACCENT if ec == ACCENT else INK)
        label(ax, 50, y + h * 0.26, sub, fs=7.4, color=GREY1)
        if i < len(stages) - 1:
            arrow(ax, (50, y - 0.3), (50, y - gap + 0.3), color=GREY1, lw=1.5)

    # side annotations
    ax.add_patch(Rectangle((2.0, top - 4 * (h + gap) - 0.5), 9.5,
                           4 * (h + gap) + h + 1, facecolor=GREY5,
                           edgecolor=GREY3, lw=1.0, zorder=0))
    label(ax, 6.7, top - 2 * (h + gap), "OFFLINE\nTRAINING", fs=8.2, color=GREY1,
          weight="bold", rot=90)

    ax.add_patch(Rectangle((2.0, top - 8 * (h + gap) - 0.5), 9.5,
                           3 * (h + gap) + h + 1, facecolor="#EAF0F6",
                           edgecolor=ACCENT, lw=1.0, zorder=0))
    label(ax, 6.7, top - 7 * (h + gap) + 2, "ONLINE\nSERVING", fs=8.2, color=ACCENT,
          weight="bold", rot=90)

    notes = [
        (0, "four heterogeneous sources"),
        (1, "prepare_paired_dataset.py"),
        (2, "prepare_*_dataset.py"),
        (3, "scripts/train.py"),
        (4, "saved every 500 steps"),
        (5, "scripts/infer.py"),
        (6, "backend/main.py :5000"),
        (7, "frontend/index.html :3000"),
        (8, "outputs/inference/"),
    ]
    for i, txt in notes:
        y = top - i * (h + gap)
        label(ax, 88, y + h / 2, txt, fs=7.2, color=GREY2, ha="left", style="italic")
    return save(fig, "fig_4_1_system_architecture")


def fig_4_2_runtime_sequence():
    """Request lifecycle through the served application."""
    fig, ax = canvas(10.2, 4.6)
    title_block(ax, "Runtime Request Lifecycle",
                "Async model loading with health gating means the server never blocks and never lies about readiness")

    lanes = [("Browser", 86), ("FastAPI", 62), ("Pipeline", 38), ("GPU", 14)]
    for name, y in lanes:
        ax.plot([16, 97], [y, y], color=GREY4, lw=1.0)
        box(ax, 2, y - 4, 13, 8, name, fc=GREY5, ec=GREY1, fs=8.2, weight="bold")

    events = [
        (20, 86, 62, "POST /api/generate\n(multipart image)", ACCENT),
        (30, 62, 62, "validate MIME,\nsize <= 50 MB", GREY1),
        (40, 62, 38, "preprocess:\nresize 512, RGB", GREY1),
        (52, 38, 14, "50 x UniPC\ndenoising steps", ACCENT),
        (66, 14, 38, "latents", GREY1),
        (76, 38, 62, "VAE decode\n-> PNG", GREY1),
        (88, 62, 86, "200 OK + PNG\n+ X-Generation-Seed", ACCENT),
    ]
    for x, y0, y1, txt, col in events:
        arrow(ax, (x, y0), (x, y1), color=col, lw=1.5)
        label(ax, x, (y0 + y1) / 2 + (7 if y1 < y0 else -7), txt, fs=7.2,
              color=col, weight="bold" if col == ACCENT else "normal")

    box(ax, 20, 96, 30, 0.1, "", fc="white", ec="white", lw=0)
    label(ax, 58, 4,
          "Before the pipeline finishes loading (~60-90 s), /api/health reports \"loading\" and "
          "/api/generate returns 503 --\nthe server accepts connections immediately but refuses work it cannot yet do.",
          fs=7.8, color=GREY1)
    return save(fig, "fig_4_2_runtime_sequence")


# =============================================================================
# CHAPTER 5 -- Methodology
# =============================================================================

def fig_5_1_sd_architecture():
    """Stable Diffusion v1.5 component map with the freeze/train boundary."""
    fig, ax = canvas(10.2, 5.6)
    title_block(ax, "Stable Diffusion v1.5 with ControlNet and LoRA: Component Map",
                "Solid outline = frozen pretrained weights.  Accent outline = trained in this project.")

    # text branch
    box(ax, 2, 78, 20, 12, "Text prompt\n(caption)", fc=GREY4, ec=GREY1, fs=8)
    box(ax, 26, 78, 22, 12, "CLIP ViT-L/14\ntext encoder\nFROZEN  123M", fc=GREY5, ec=GREY2, fs=7.8)
    arrow(ax, (22, 84), (25.6, 84), color=GREY2)
    label(ax, 37, 74, "77 x 768 token embeddings", fs=7.2, color=GREY2, style="italic")

    # image branch
    box(ax, 2, 56, 20, 12, "Colour target\n(training only)", fc=GREY4, ec=GREY1, fs=8)
    box(ax, 26, 56, 22, 12, "VAE encoder\nFROZEN  34M", fc=GREY5, ec=GREY2, fs=7.8)
    arrow(ax, (22, 62), (25.6, 62), color=GREY2)
    label(ax, 37, 52, "64 x 64 x 4 latent", fs=7.2, color=GREY2, style="italic")

    # conditioning branch
    box(ax, 2, 26, 20, 14, "Greyscale /\nthermal input\n[0, 1]", fc="#EAF0F6", ec=ACCENT, lw=1.6, fs=8)
    box(ax, 26, 24, 22, 18, "CONTROLNET\nTRAINABLE  361M\n\ntrainable copy of the\nUNet encoder blocks",
        fc="#EAF0F6", ec=ACCENT, lw=2.0, fs=7.8)
    arrow(ax, (22, 33), (25.6, 33), color=ACCENT, lw=1.6)

    # UNet
    box(ax, 56, 24, 26, 66, "", fc="white", ec=GREY1, lw=1.5)
    label(ax, 69, 86, "SD v1.5 UNet", fs=9.4, weight="bold", color=INK)
    label(ax, 69, 82, "860M params, base weights FROZEN", fs=7.4, color=GREY2)
    for i, (nm, y) in enumerate([("down blocks", 68), ("mid block", 54),
                                 ("up blocks", 40)]):
        box(ax, 59, y, 20, 10, nm, fc=GREY5, ec=GREY2, fs=7.8)
        if i < 2:
            arrow(ax, (69, y), (69, y - 4), color=GREY2)
    box(ax, 59, 27, 20, 9, "LoRA adapters\nr=8 on to_q/k/v/out",
        fc="#EAF0F6", ec=ACCENT, lw=1.8, fs=7.4)
    label(ax, 69, 22, "TRAINABLE  ~1.6M", fs=7.3, color=ACCENT, weight="bold")

    # injections
    arrow(ax, (48, 84), (58, 74), color=GREY2, rad=-0.15)
    label(ax, 52, 91, "cross-attention\nconditioning", fs=7.0, color=GREY2)
    arrow(ax, (48, 36), (58, 64), color=ACCENT, lw=1.7, rad=-0.2)
    label(ax, 50, 46, "residual\ninjection\n(13 tensors)", fs=7.2, color=ACCENT, weight="bold")
    arrow(ax, (48, 62), (58, 58), color=GREY2, rad=-0.1)

    # output
    box(ax, 86, 56, 12, 14, "noise\nprediction\neps_theta", fc="white", ec=GREY1, fs=7.6)
    arrow(ax, (82, 60), (85.6, 62), color=GREY2)
    box(ax, 86, 30, 12, 14, "VAE decoder\nFROZEN\n-> RGB", fc=GREY5, ec=GREY2, fs=7.4)
    arrow(ax, (92, 56), (92, 44.5), color=GREY2)
    label(ax, 92, 26, "inference\nonly", fs=7.0, color=GREY2, style="italic")

    ax.add_patch(Rectangle((0.5, 2), 99, 15, facecolor=GREY5, edgecolor=GREY2, lw=1.0, zorder=0))
    label(ax, 50, 12.5, "TRAINABLE SURFACE", fs=8.4, weight="bold", color=ACCENT)
    label(ax, 50, 6.5,
          "ControlNet 361M  +  LoRA ~1.6M   =   ~363M of ~1,380M total parameters carry gradients.\n"
          "The VAE (34M), CLIP text encoder (123M) and the entire 860M UNet backbone never move.",
          fs=8.1, color=INK)
    return save(fig, "fig_5_1_sd_architecture")


def fig_5_2_controlnet_injection():
    """How ControlNet residuals enter the UNet decoder path."""
    fig, ax = canvas(10.2, 5.2)
    title_block(ax, "ControlNet Residual Injection Mechanism",
                "A trainable encoder copy produces 13 residual tensors that are added into the frozen UNet's skip path")

    label(ax, 22, 88, "CONTROLNET  (trainable copy)", fs=9, weight="bold", color=ACCENT)
    label(ax, 74, 88, "SD v1.5 UNET  (frozen)", fs=9, weight="bold", color=GREY1)

    box(ax, 4, 74, 17, 8, "conditioning\nembedding (4 conv)", fc="#EAF0F6", ec=ACCENT, lw=1.5, fs=7.2)
    cn_y = [62, 50, 38, 26]
    un_y = [62, 50, 38, 26]
    for i, y in enumerate(cn_y):
        box(ax, 4, y, 17, 9, f"down block {i + 1}\n(copied weights)", fc="#EAF0F6",
            ec=ACCENT, lw=1.5, fs=7.1)
        if i == 0:
            arrow(ax, (12.5, 74), (12.5, 71), color=ACCENT)
        else:
            arrow(ax, (12.5, cn_y[i - 1]), (12.5, y + 9), color=ACCENT)
        box(ax, 25, y + 1.5, 8, 6, "zero\nconv", fc="white", ec=ACCENT, lw=1.4, fs=6.8)
        arrow(ax, (21, y + 4.5), (24.6, y + 4.5), color=ACCENT)

    box(ax, 4, 14, 17, 8, "mid block", fc="#EAF0F6", ec=ACCENT, lw=1.5, fs=7.2)
    arrow(ax, (12.5, 26), (12.5, 22), color=ACCENT)
    box(ax, 25, 15.5, 8, 6, "zero\nconv", fc="white", ec=ACCENT, lw=1.4, fs=6.8)
    arrow(ax, (21, 18), (24.6, 18), color=ACCENT)

    # UNet side
    for i, y in enumerate(un_y):
        box(ax, 58, y, 17, 9, f"down block {i + 1}", fc=GREY5, ec=GREY2, fs=7.1)
        box(ax, 80, y, 17, 9, f"up block {4 - i}", fc=GREY5, ec=GREY2, fs=7.1)
        ax.annotate("", xy=(79.6, y + 4.5), xytext=(75.4, y + 4.5),
                    arrowprops=dict(arrowstyle="-|>", color=GREY3, lw=1.1,
                                    linestyle=(0, (3, 2))))
        # residual addition marker
        cx = 77.5
        ax.add_patch(plt.Circle((cx, y + 4.5), 1.9, facecolor="white",
                                edgecolor=ACCENT, lw=1.5, zorder=5))
        ax.text(cx, y + 4.5, "+", ha="center", va="center", fontsize=9,
                color=ACCENT, fontweight="bold", zorder=6)
        arrow(ax, (33, y + 4.5), (75.4, y + 4.5), color=ACCENT, lw=1.2, rad=0.06)

    box(ax, 58, 14, 17, 8, "mid block", fc=GREY5, ec=GREY2, fs=7.1)
    ax.add_patch(plt.Circle((77.5, 18), 1.9, facecolor="white", edgecolor=ACCENT,
                            lw=1.5, zorder=5))
    ax.text(77.5, 18, "+", ha="center", va="center", fontsize=9, color=ACCENT,
            fontweight="bold", zorder=6)
    arrow(ax, (33, 18), (75.4, 18), color=ACCENT, lw=1.2, rad=0.06)

    label(ax, 45, 70, "13 residual tensors", fs=7.6, color=ACCENT, weight="bold")

    ax.add_patch(Rectangle((0.5, 2), 99, 9, facecolor="#EAF0F6", edgecolor=ACCENT,
                           lw=1.2, zorder=0))
    label(ax, 50, 6.5,
          "Zero-initialised convolutions mean the injection contributes exactly nothing at step 0: training starts as an "
          "unmodified\nSD v1.5 and the control signal grows in only as it earns loss reduction. This is why fine-tuning "
          "cannot catastrophically damage the frozen backbone.",
          fs=7.9, color=INK)
    return save(fig, "fig_5_2_controlnet_injection")


def fig_5_3_lora_placement():
    """Where the rank-8 adapters actually sit inside a transformer block."""
    fig, ax = canvas(10.2, 4.4)
    title_block(ax, "LoRA Adapter Placement Inside a UNet Attention Block",
                "As configured in this project: r = 8, alpha = 8, dropout = 0.0, attention projections only")

    box(ax, 3, 20, 22, 62, "", fc="white", ec=GREY1, lw=1.4)
    label(ax, 14, 78, "Transformer block", fs=8.6, weight="bold", color=INK)
    for nm, y, adapted in [("LayerNorm", 68, False), ("Self-attention", 55, True),
                           ("Cross-attention", 42, True), ("Feed-forward", 29, False)]:
        box(ax, 6, y, 16, 9, nm, fc="#EAF0F6" if adapted else GREY5,
            ec=ACCENT if adapted else GREY2, lw=1.6 if adapted else 1.0, fs=7.4)
        if adapted:
            label(ax, 23.5, y + 4.5, "adapted", fs=6.9, color=ACCENT, ha="left",
                  weight="bold")

    arrow(ax, (25, 50), (33, 50), color=ACCENT, lw=1.6)
    label(ax, 29, 54, "expand", fs=7.0, color=ACCENT)

    box(ax, 34, 20, 62, 62, "", fc="white", ec=GREY1, lw=1.4)
    label(ax, 65, 78, "Attention projections: which are adapted", fs=8.6,
          weight="bold", color=INK)
    projections = [("to_q", True), ("to_k", True), ("to_v", True),
                   ("to_out.0", True), ("ff.net.0.proj", False), ("ff.net.2", False)]
    for i, (nm, adapted) in enumerate(projections):
        col, row = i % 3, i // 3
        x = 38 + col * 19
        y = 58 - row * 16
        box(ax, x, y, 16, 11, "", fc="#EAF0F6" if adapted else GREY5,
            ec=ACCENT if adapted else GREY3,
            lw=1.7 if adapted else 1.0,
            ls="-" if adapted else (0, (3, 2)))
        label(ax, x + 8, y + 7.4, nm, fs=8.0, weight="bold",
              color=ACCENT if adapted else GREY2)
        label(ax, x + 8, y + 3.0, "r = 8 adapter" if adapted else "not targeted",
              fs=6.9, color=ACCENT if adapted else GREY3)

    label(ax, 65, 25,
          "The Phase-0 thermal configuration additionally targeted ff.net.0.proj and ff.net.2 at r = 16 with\n"
          "dropout 0.1. The deployed configuration is deliberately narrower -- see Chapter 10.",
          fs=7.6, color=GREY1)

    ax.add_patch(Rectangle((0.5, 2), 99, 12, facecolor=GREY5, edgecolor=GREY2, lw=1.0, zorder=0))
    label(ax, 50, 8,
          "Attention projections are targeted because they control what the model attends to and how features are mixed --\n"
          "the mechanism through which a colourisation prior is expressed. Convolutional feature extractors are left frozen.",
          fs=8.0, color=INK)
    return save(fig, "fig_5_3_lora_placement")


def fig_5_4_freeze_map():
    """Parameter budget: frozen versus trainable."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.6),
                                   gridspec_kw={"width_ratios": [1.05, 1]})

    # -- pie: parameter counts
    comps = ["UNet backbone\n860M (frozen)", "ControlNet\n361M (trained)",
             "CLIP text enc.\n123M (frozen)", "VAE\n34M (frozen)",
             "LoRA\n1.6M (trained)"]
    vals = [860, 361, 123, 34, 1.6]
    colors = [GREY4, ACCENT, GREY3, GREY2, "#5B8FBF"]
    explode = [0, 0.07, 0, 0, 0.16]
    w, t, a = ax1.pie(vals, labels=None, colors=colors, explode=explode,
                      startangle=90, counterclock=False,
                      autopct=lambda p: f"{p:.1f}%", pctdistance=0.72,
                      wedgeprops=dict(edgecolor="white", linewidth=1.4),
                      textprops=dict(fontsize=7.6, color="white", fontweight="bold"))
    a[2].set_color(INK); a[3].set_color(INK); a[4].set_color(INK)
    ax1.legend(w, comps, loc="center left", bbox_to_anchor=(-0.28, 0.5),
               fontsize=7.2, frameon=False)
    ax1.set_title("Parameter distribution across the five stacked models",
                  fontsize=9, pad=12)
    ax1.grid(False)

    # -- bar: trainable vs frozen
    ax2.barh(["Frozen"], [1017], color=GREY4, edgecolor=GREY1, lw=1.1, height=0.5, zorder=3)
    ax2.barh(["Trainable"], [362.6], color=ACCENT, edgecolor=GREY1, lw=1.1, height=0.5, zorder=3)
    ax2.text(1017 + 20, 0, "1,017M  (73.7%)", va="center", fontsize=8.6, fontweight="bold")
    ax2.text(362.6 + 20, 1, "363M  (26.3%)", va="center", fontsize=8.6,
             fontweight="bold", color=ACCENT)
    ax2.set_xlim(0, 1450)
    ax2.set_xlabel("Parameters (millions)")
    ax2.set_title("Freeze / train boundary", fontsize=9, pad=12)
    ax2.grid(axis="y", visible=False)
    ax2.set_axisbelow(True)
    bare_axes(ax2)
    ax2.text(0.98, 0.06,
             "Of the trainable share, 99.6% is ControlNet.\nThe LoRA adapter is 0.1% of the whole system.",
             transform=ax2.transAxes, ha="right", fontsize=7.4, color=GREY1)

    fig.suptitle("Parameter Budget and the Freeze / Train Boundary",
                 fontsize=10.4, fontweight="bold", y=1.02)
    return save(fig, "fig_5_4_freeze_map")


SYSTEM_FIGURES = [
    fig_3_1_class_sizes,
    fig_3_2_split,
    fig_3_3_resolution,
    fig_3_4_prep_pipeline,
    fig_3_5_normalisation,
    fig_4_1_system_architecture,
    fig_4_2_runtime_sequence,
    fig_5_1_sd_architecture,
    fig_5_2_controlnet_injection,
    fig_5_3_lora_placement,
    fig_5_4_freeze_map,
]
