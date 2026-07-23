"""
fig_concepts.py -- Chapter 1 (Introduction) and Chapter 2 (Literature Review)
figures for the ThermoVision AI report.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from figures import (
    canvas, box, arrow, label, title_block, save,
    ACCENT, WARN, INK, GREY1, GREY2, GREY3, GREY4, GREY5,
)


# =============================================================================
# CHAPTER 1 -- Introduction
# =============================================================================

def fig_1_1_modality_gap():
    """What a thermal sensor measures versus what a visible sensor measures."""
    fig, ax = canvas(10.2, 5.0)
    title_block(ax, "The Cross-Spectral Information Gap",
                "Two sensors observing one scene record physically different quantities")

    box(ax, 4, 62, 26, 20, "THERMAL / LWIR SENSOR\n8-14 um band",
        fc=GREY5, ec=GREY1, weight="bold", fs=9.5)
    box(ax, 70, 62, 26, 20, "VISIBLE SENSOR\n0.4-0.7 um band",
        fc=GREY5, ec=GREY1, weight="bold", fs=9.5)
    box(ax, 38, 64, 24, 16, "SAME\nPHYSICAL SCENE", fc="white", ec=ACCENT,
        lw=1.8, weight="bold", fs=9.5, tc=ACCENT)
    arrow(ax, (38, 72), (30.5, 72), color=GREY1)
    arrow(ax, (62, 72), (69.5, 72), color=GREY1)

    left_items = ["Emitted radiation (surface temperature)",
                  "Penetrates smoke, fog, total darkness",
                  "Opaque to glass",
                  "Independent of scene illumination",
                  "Typically 320x240 to 640x480"]
    right_items = ["Reflected radiation (albedo / colour)",
                   "Defeated by darkness, smoke, glare",
                   "Sees through glass; records reflections",
                   "Entirely dependent on illumination",
                   "Typically 1080p to 12 MP and beyond"]

    for i, (l, r) in enumerate(zip(left_items, right_items)):
        y = 52 - i * 9.2
        label(ax, 30, y, l, fs=8.2, color=GREY1, ha="right")
        label(ax, 70, y, r, fs=8.2, color=GREY1, ha="left")
        ax.plot([31.5, 36], [y, y], color=GREY3, lw=0.8)
        ax.plot([64, 68.5], [y, y], color=GREY3, lw=0.8)

    ax.plot([50, 50], [4, 60], color=GREY3, lw=1.0, ls=(0, (4, 3)))
    label(ax, 50, 1.5,
          "Information present on one side but absent on the other cannot be recovered by any model:\n"
          "it was never sampled by the sensor in the first place.",
          fs=8.4, color=WARN, weight="bold")
    return save(fig, "fig_1_1_modality_gap")


def fig_1_2_one_to_many():
    """The ill-posed inverse problem at the heart of thermal-to-RGB."""
    fig, ax = canvas(10.2, 4.8)
    title_block(ax, "The One-to-Many Mapping Problem",
                "A single thermal observation is consistent with many different visible-light scenes")

    box(ax, 4, 42, 23, 21,
        "THERMAL INPUT\n\nTwo parked cars,\nboth at 21 C:\nidentical signature",
        fc=GREY4, ec=GREY1, fs=8.4)
    box(ax, 35, 44, 17, 17, "MODEL\n\np(RGB | thermal)", fc="white", ec=ACCENT,
        lw=1.7, fs=8.6, weight="bold", tc=ACCENT)
    arrow(ax, (27.5, 52.5), (35, 52.5), color=GREY1)

    for txt, y in [("Red car", 76), ("Blue car", 59), ("White car", 42), ("Black car", 25)]:
        box(ax, 62, y, 17, 12.5, txt, fc=GREY5, ec=GREY2, fs=8.3)
        arrow(ax, (52, 52.5), (61.5, y + 6.2), color=GREY3, rad=0.12)
        label(ax, 80, y + 6.2, "valid", fs=7.5, color=GREY2, ha="left", style="italic")

    box(ax, 62, 6, 17, 12.5, "Statistical mean\n(desaturated grey)", fc="white",
        ec=WARN, lw=1.5, fs=7.9, tc=WARN)
    arrow(ax, (52, 47), (61.5, 12.5), color=WARN, rad=-0.16, ls=(0, (3, 2)))

    label(ax, 88, 55, "A deterministic\nregressor collapses\nall of these onto\ntheir average.",
          fs=8.1, color=WARN, ha="left")
    label(ax, 22, 22,
          "A generative model instead samples from the\n"
          "distribution: different random seeds yield\n"
          "different, individually plausible colourisations.\n"
          "This is exactly what the deployed best-of-N\n"
          "seed-selection mode exploits.",
          fs=8.1, color=ACCENT, ha="center")
    return save(fig, "fig_1_2_one_to_many")


def fig_1_3_applications():
    """Application domains for thermal-to-visible translation."""
    fig, ax = canvas(10.2, 5.4)
    title_block(ax, "Application Domains for Thermal-to-Visible Translation",
                "Each domain already deploys thermal sensing; each benefits from an operator-interpretable RGB view")

    apps = [
        ("Night Operations", "Dismounted navigation and\ntarget identification under\nzero ambient illumination"),
        ("Search and Rescue", "Locating casualties through\nsmoke, foliage and rubble;\nUAV-mounted area survey"),
        ("Autonomous Vehicles", "Perception redundancy where\nRGB and LiDAR degrade:\nfog, glare, night driving"),
        ("Perimeter Security", "Intrusion detection with\noperator-interpretable\nfootage for later review"),
        ("Industrial Inspection", "Electrical and mechanical\nfault localisation across\nplant equipment"),
        ("Building Diagnostics", "Thermal-bridge and\ninsulation-defect surveys\nfor energy auditing"),
        ("Wildlife Monitoring", "Nocturnal population census\nand anti-poaching patrol\nwithout visible light"),
        ("Firefighting", "Through-smoke navigation\nand hot-spot localisation\nin structure fires"),
        ("Medical Thermography", "Perfusion and inflammation\nscreening as an adjunct\ndiagnostic modality"),
    ]
    for i, (name, desc) in enumerate(apps):
        col, row = i % 3, i // 3
        x = 3 + col * 32
        y = 60 - row * 23
        box(ax, x, y, 29, 19.5, "", fc="white", ec=GREY2, lw=1.2)
        label(ax, x + 14.5, y + 15.0, name, fs=8.8, color=ACCENT, weight="bold")
        label(ax, x + 14.5, y + 6.0, desc, fs=7.5, color=GREY1)
    return save(fig, "fig_1_3_applications")


def fig_1_4_problem_framing():
    """Problem statement expressed as a formal transform."""
    fig, ax = canvas(10.2, 3.0)
    title_block(ax, "Problem Statement", None, y=95)

    box(ax, 3, 34, 20, 34, "INPUT\n\nSingle-channel\nintensity map\nI : R^(HxW)",
        fc=GREY4, ec=GREY1, fs=8.4)
    box(ax, 32, 34, 34, 34,
        "LEARNED TRANSFORM\n\nG_theta : R^(HxW) -> R^(HxWx3)\n\n"
        "conditioned on I for structure,\ntext prompt c for semantics,\n"
        "seed z for sample diversity",
        fc="white", ec=ACCENT, lw=1.8, fs=8.4, tc=INK)
    box(ax, 75, 34, 22, 34, "OUTPUT\n\nPhotorealistic\nRGB estimate\nY_hat : R^(HxWx3)",
        fc=GREY4, ec=GREY1, fs=8.4)
    arrow(ax, (23.5, 51), (31.5, 51), color=GREY1, lw=1.6)
    arrow(ax, (66.5, 51), (74.5, 51), color=GREY1, lw=1.6)

    label(ax, 50, 24,
          "Success criterion:  Y_hat must be structurally faithful to I and photometrically plausible --\n"
          "not necessarily photometrically identical to the unobserved ground truth Y.",
          fs=8.4, color=INK)
    label(ax, 50, 9,
          "That distinction is the whole problem. Structure is recoverable; true colour, in the thermal case, is not.",
          fs=8.3, color=WARN, weight="bold")
    return save(fig, "fig_1_4_problem_framing")


# =============================================================================
# CHAPTER 2 -- Literature review / background
# =============================================================================

def fig_2_1_lineage():
    """Chronological lineage of the architectures this project builds on."""
    fig, ax = canvas(10.2, 4.3)
    title_block(ax, "Lineage of Conditional Image-Translation Architectures",
                "Each family addresses a specific failure of the one preceding it")

    nodes = [
        (2014, "GAN", "Adversarial loss\nreplaces pixel MSE", 0),
        (2015, "U-Net", "Skip connections\npreserve structure", 1),
        (2016, "Pix2Pix", "Paired translation\nwith PatchGAN", 0),
        (2017, "CycleGAN", "Unpaired via\ncycle consistency", 1),
        (2020, "DDPM", "Iterative denoising;\nstable training", 0),
        (2022, "LDM / SD", "Diffusion in latent\nspace: 48x cheaper", 1),
        (2022, "LoRA", "Low-rank adapters;\n<1% params trained", 0),
        (2023, "ControlNet", "Spatial control via\nresidual injection", 1),
    ]
    used = {"U-Net", "LDM / SD", "LoRA", "ControlNet"}
    for i, (yr, name, desc, lane) in enumerate(nodes):
        x = 2.5 + i * 12.2
        y = 50 if lane == 0 else 20
        is_used = name in used
        box(ax, x, y, 11.0, 18, "", fc="#EAF0F6" if is_used else "white",
            ec=ACCENT if is_used else GREY2, lw=1.6 if is_used else 1.1)
        label(ax, x + 5.5, y + 13.4, name, fs=8.4, weight="bold",
              color=ACCENT if is_used else INK)
        label(ax, x + 5.5, y + 5.6, desc, fs=7.1, color=GREY1)
        label(ax, x + 5.5, y - 3.4, str(yr), fs=7.7, color=GREY2, weight="bold")
        if i < len(nodes) - 1:
            nx = 2.5 + (i + 1) * 12.2
            ny = 50 if nodes[i + 1][3] == 0 else 20
            arrow(ax, (x + 11.2, y + 9), (nx - 0.2, ny + 9), color=GREY3)

    ax.add_patch(Rectangle((0.5, 2), 99, 9, facecolor="#EAF0F6",
                           edgecolor=ACCENT, lw=1.2, zorder=0))
    label(ax, 50, 6.5,
          "Shaded nodes are the four components this project composes: a U-Net denoiser inside a latent diffusion "
          "model,\nspatially conditioned by ControlNet and domain-adapted by LoRA.",
          fs=8.2, color=ACCENT, weight="bold")
    return save(fig, "fig_2_1_lineage")


def fig_2_2_baselines():
    """Block diagrams of the three classical translation baselines."""
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.6))
    for ax in axes:
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off"); ax.grid(False)

    # (a) CNN encoder-decoder
    ax = axes[0]
    ax.text(50, 97, "(a) CNN Encoder-Decoder", fontsize=9.4, fontweight="bold",
            ha="center", color=INK)
    for w, y, t in [(62, 74, "conv 64"), (46, 60, "conv 128"), (30, 46, "conv 256")]:
        box(ax, 50 - w / 2, y, w, 10, t, fc=GREY5, ec=GREY2, fs=7.5)
    for w, y, t in [(46, 32, "deconv 128"), (62, 18, "deconv 64")]:
        box(ax, 50 - w / 2, y, w, 10, t, fc=GREY5, ec=GREY2, fs=7.5)
    for y0, y1 in [(74, 70), (60, 56), (46, 42), (32, 28)]:
        arrow(ax, (50, y0), (50, y1), color=GREY2)
    ax.text(50, 6, "Bottleneck discards fine detail;\nMSE training seeks the mean\n-> blurred, desaturated output",
            fontsize=7.3, ha="center", color=WARN)

    # (b) U-Net
    ax = axes[1]
    ax.text(50, 97, "(b) U-Net", fontsize=9.4, fontweight="bold", ha="center", color=INK)
    for y in (76, 62, 48):
        box(ax, 5, y, 26, 10, "", fc=GREY5, ec=GREY2)
        box(ax, 69, y, 26, 10, "", fc=GREY5, ec=GREY2)
        ax.annotate("", xy=(68.6, y + 5), xytext=(31.4, y + 5),
                    arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.25,
                                    linestyle=(0, (3, 2))))
    box(ax, 34, 32, 32, 10, "bottleneck", fc=GREY4, ec=GREY1, fs=7.5)
    arrow(ax, (18, 48), (40, 42), color=GREY2, rad=-0.2)
    arrow(ax, (60, 42), (82, 48), color=GREY2, rad=-0.2)
    ax.text(50, 20, "Dashed skips carry high-frequency\ndetail past the bottleneck",
            fontsize=7.3, ha="center", color=ACCENT)
    ax.text(50, 6, "Structure is preserved, but a pixel loss\nstill produces blur; no pretrained prior",
            fontsize=7.3, ha="center", color=WARN)

    # (c) Pix2Pix
    ax = axes[2]
    ax.text(50, 97, "(c) Pix2Pix (conditional GAN)", fontsize=9.4,
            fontweight="bold", ha="center", color=INK)
    box(ax, 4, 74, 28, 12, "Input (grey)", fc=GREY5, ec=GREY2, fs=7.5)
    box(ax, 40, 74, 30, 12, "Generator\n(U-Net)", fc="white", ec=GREY1, fs=7.5)
    box(ax, 40, 52, 30, 12, "Fake RGB", fc=GREY5, ec=GREY2, fs=7.5)
    box(ax, 74, 52, 22, 12, "Real RGB", fc=GREY4, ec=GREY2, fs=7.5)
    box(ax, 40, 28, 30, 12, "Discriminator\n(PatchGAN)", fc="white", ec=WARN, lw=1.4, fs=7.5)
    arrow(ax, (32, 80), (39.5, 80), color=GREY2)
    arrow(ax, (55, 74), (55, 64.5), color=GREY2)
    arrow(ax, (55, 52), (55, 40.5), color=GREY2)
    arrow(ax, (82, 52), (68, 40), color=GREY2, rad=0.25)
    ax.text(50, 16, "Adversarial loss forces sharp,\nrealistic texture", fontsize=7.3,
            ha="center", color=ACCENT)
    ax.text(50, 5, "Unstable to train; needs exactly\naligned pairs; no pretrained prior",
            fontsize=7.3, ha="center", color=WARN)

    fig.suptitle("Classical Image-Translation Baselines and Their Failure Modes",
                 fontsize=10.4, fontweight="bold", y=1.04)
    return save(fig, "fig_2_2_baselines")


def fig_2_3_diffusion_process():
    """Forward noising and learned reverse denoising."""
    fig, ax = canvas(10.2, 4.1)
    title_block(ax, "Denoising Diffusion: Forward Corruption and Learned Reversal",
                "The network never paints an image directly; it repeatedly predicts the noise to subtract")

    rng = np.random.default_rng(7)
    base = np.clip(np.add.outer(np.linspace(0.12, 0.88, 26),
                                np.linspace(-0.18, 0.18, 26)), 0, 1)
    steps = 6
    for i in range(steps):
        a = 1.0 - i / (steps - 1)
        img = np.clip(np.sqrt(a) * base + np.sqrt(1 - a) * rng.normal(0.5, 0.3, base.shape), 0, 1)
        x = 5 + i * 15.2
        ax.imshow(img, cmap="gray", extent=(x, x + 11.5, 44, 70), zorder=2,
                  vmin=0, vmax=1, aspect="auto")
        ax.add_patch(Rectangle((x, 44), 11.5, 26, fill=False, edgecolor=GREY1,
                               lw=1.1, zorder=3))
        label(ax, x + 5.75, 40, f"t = {i * 200}", fs=8.0, color=GREY1)
        if i < steps - 1:
            arrow(ax, (x + 11.9, 57), (x + 14.8, 57), color=GREY2)

    label(ax, 50, 86, "FORWARD PROCESS   q(x_t | x_0)   --   fixed, closed-form, nothing is learned",
          fs=8.5, color=GREY1, weight="bold")
    arrow(ax, (8, 80), (92, 80), color=GREY2, lw=1.6)
    label(ax, 50, 30, "REVERSE PROCESS   p_theta(x_t-1 | x_t)   --   learned by the UNet",
          fs=8.5, color=ACCENT, weight="bold")
    arrow(ax, (92, 24), (8, 24), color=ACCENT, lw=1.6)

    label(ax, 50, 13,
          "Training objective:   L = E_{x,eps,t} [ || eps  -  eps_theta(x_t, t, c) ||^2 ]\n"
          "A random timestep t is drawn per sample, exactly that much noise is added, and the network must name it.",
          fs=8.3, color=INK)
    label(ax, 50, 2.5,
          "Because t is redrawn every step, the per-step loss is dominated by which t was sampled rather than by model "
          "quality.\nThis is why the raw loss curve is a weak convergence signal and visual validation is the real check "
          "(Chapter 9).",
          fs=7.7, color=WARN, style="italic")
    return save(fig, "fig_2_3_diffusion_process")


def fig_2_4_latent_diffusion():
    """Why latent-space diffusion is tractable on a 6 GB GPU."""
    fig, ax = canvas(10.2, 4.5)
    title_block(ax, "Pixel-Space versus Latent-Space Diffusion",
                "Stable Diffusion moves the expensive iterative loop into a 48x smaller tensor")

    label(ax, 50, 87, "PIXEL-SPACE DIFFUSION (DDPM)", fs=9, weight="bold", color=GREY1)
    box(ax, 9, 64, 21, 14, "512 x 512 x 3\n786,432 values", fc=GREY4, ec=GREY1, fs=8)
    box(ax, 39, 64, 23, 14, "Denoising U-Net\nx 50 iterations", fc="white", ec=GREY1, fs=8)
    box(ax, 71, 64, 21, 14, "512 x 512 x 3\noutput", fc=GREY4, ec=GREY1, fs=8)
    arrow(ax, (30.5, 71), (38.5, 71), color=GREY2)
    arrow(ax, (62.5, 71), (70.5, 71), color=GREY2)
    label(ax, 50.5, 59.5, "every one of the 50 iterations operates on the full-resolution tensor",
          fs=7.8, color=WARN, style="italic")

    label(ax, 50, 49, "LATENT-SPACE DIFFUSION (Stable Diffusion v1.5)", fs=9,
          weight="bold", color=ACCENT)
    box(ax, 2, 25, 15, 14, "512x512x3\npixels", fc=GREY4, ec=GREY1, fs=7.5)
    box(ax, 20, 25, 13, 14, "VAE\nencoder\n(frozen)", fc=GREY5, ec=GREY2, fs=7.3)
    box(ax, 36, 25, 22, 14, "64 x 64 x 4\n16,384 values\nU-Net x 50 iters",
        fc="white", ec=ACCENT, lw=1.8, fs=7.4)
    box(ax, 61, 25, 13, 14, "VAE\ndecoder\n(frozen)", fc=GREY5, ec=GREY2, fs=7.3)
    box(ax, 77, 25, 15, 14, "512x512x3\npixels", fc=GREY4, ec=GREY1, fs=7.5)
    for x0, x1 in [(17, 19.6), (33, 35.6), (58, 60.6), (74, 76.6)]:
        arrow(ax, (x0, 32), (x1, 32), color=GREY2)
    label(ax, 47, 20.5,
          "the iterative loop runs on a 48x smaller tensor: this is what makes 512x512 diffusion fit in 6 GB of VRAM",
          fs=7.8, color=ACCENT, style="italic")

    ax.add_patch(Rectangle((0.5, 2), 99, 11.5, facecolor=GREY5, edgecolor=GREY2, lw=1.0, zorder=0))
    label(ax, 50, 7.8,
          "786,432 / 16,384 = 48x fewer values per denoising step.  The VAE is trained once, is domain-agnostic, and is\n"
          "therefore kept frozen throughout this project: no part of the training budget is spent on it.",
          fs=8.2, color=INK)
    return save(fig, "fig_2_4_latent_diffusion")


def fig_2_5_lora_concept():
    """LoRA low-rank decomposition, from first principles."""
    fig, ax = canvas(10.2, 4.2)
    title_block(ax, "Low-Rank Adaptation (LoRA): Parameter-Efficient Fine-Tuning",
                "The frozen weight matrix is left untouched; a trainable low-rank correction is added beside it")

    label(ax, 24, 84, "FULL FINE-TUNING", fs=9, weight="bold", color=WARN)
    box(ax, 10, 46, 28, 30, "W\n\nd x k  =  768 x 768\n589,824 parameters\nALL TRAINABLE",
        fc="#F6EAEA", ec=WARN, lw=1.7, fs=8.2, tc=INK)
    label(ax, 24, 40, "Requires optimiser state for every\nweight: ~12 bytes/param in AdamW.\n"
                      "Infeasible for 860M UNet params on 6 GB.",
          fs=7.8, color=WARN)

    ax.plot([50, 50], [8, 80], color=GREY3, lw=1.0, ls=(0, (4, 3)))

    label(ax, 76, 84, "LOW-RANK ADAPTATION", fs=9, weight="bold", color=ACCENT)
    box(ax, 56, 46, 18, 30, "W\n\nFROZEN\n(no gradient,\nno optimiser state)",
        fc=GREY4, ec=GREY2, lw=1.3, fs=7.9)
    box(ax, 80, 62, 15, 14, "B\n768 x r", fc="#EAF0F6", ec=ACCENT, lw=1.6, fs=8.0)
    box(ax, 80, 46, 15, 14, "A\nr x 768", fc="#EAF0F6", ec=ACCENT, lw=1.6, fs=8.0)
    label(ax, 87.5, 79, "TRAINABLE", fs=7.6, color=ACCENT, weight="bold")

    label(ax, 76, 38, "h  =  Wx  +  (alpha / r) . B A x", fs=9.2, color=INK, weight="bold")
    label(ax, 76, 31,
          "With r = 8:  2 x 768 x 8 = 12,288 parameters\nper adapted projection, versus 589,824.\n"
          "A 98 percent reduction in trainable weights.",
          fs=7.8, color=ACCENT)

    ax.add_patch(Rectangle((0.5, 2), 99, 13, facecolor=GREY5, edgecolor=GREY2, lw=1.0, zorder=0))
    label(ax, 50, 8.5,
          "As deployed in this project: r = 8, alpha = 8, dropout = 0.0, applied to the attention projections\n"
          "to_q, to_k, to_v and to_out.0 only.  Adapter size on disk: 6.2 MB against a 3.4 GB UNet.",
          fs=8.2, color=INK, weight="bold")
    return save(fig, "fig_2_5_lora_concept")


CONCEPT_FIGURES = [
    fig_1_1_modality_gap,
    fig_1_2_one_to_many,
    fig_1_3_applications,
    fig_1_4_problem_framing,
    fig_2_1_lineage,
    fig_2_2_baselines,
    fig_2_3_diffusion_process,
    fig_2_4_latent_diffusion,
    fig_2_5_lora_concept,
]
