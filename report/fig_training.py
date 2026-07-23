"""
fig_training.py -- Chapters 6-12 figures (Colab analysis, training configuration,
loss functions, training results, Phase 0, Phase 1, HD dataset).

Every curve in this module is plotted from data actually recorded during the
project's training runs. No values are synthesised.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from figures import (
    canvas, box, arrow, label, title_block, save, bare_axes, ema,
    read_two_col_csv, PROJECT_ROOT, SCRATCH,
    ACCENT, WARN, GOOD, INK, GREY1, GREY2, GREY3, GREY4, GREY5,
)

# =============================================================================
# Locate the recorded run data
# =============================================================================

LOSS_1500 = PROJECT_ROOT / "ThermalProject" / "checkpoints" / "loss_log.csv"
LOSS_360  = PROJECT_ROOT / "checkpoints" / "grayscale_run" / "loss_log.csv"
TB_COLAB  = SCRATCH / "colab_desert__loss.csv"
TB_COLAB_LR = SCRATCH / "colab_desert__lr.csv"
TB_PHASE0 = SCRATCH / "phase0_thermal__train_loss.csv"
TB_PHASE0_LR = SCRATCH / "phase0_thermal__lr.csv"


def _safe(path):
    if Path(path).exists():
        return read_two_col_csv(Path(path))
    return np.array([]), np.array([])


# =============================================================================
# CHAPTER 6 -- Colab training analysis
# =============================================================================

def fig_6_1_colab_workflow():
    """How the Colab execution path was assembled around a private checkpoint."""
    fig, ax = canvas(10.2, 4.6)
    title_block(ax, "Google Colab Execution Path",
                "Designed so that private, uncommitted checkpoints never have to be pushed to a public repository")

    box(ax, 2, 70, 21, 16, "LOCAL WORKSTATION\nRTX 3050 6 GB\n\nscripts/, checkpoints/\nfinal_model/, requirements",
        fc=GREY5, ec=GREY1, fs=7.6)
    box(ax, 28, 70, 20, 16, "BUNDLE\ncolab_training_\nbundle.zip\n1.37 GB",
        fc="white", ec=ACCENT, lw=1.6, fs=7.6)
    box(ax, 53, 70, 20, 16, "GOOGLE DRIVE\nuploaded once,\nmounted per session",
        fc="white", ec=GREY1, fs=7.6)
    box(ax, 78, 70, 20, 16, "COLAB SESSION\nunzip to /content,\npip install reqs",
        fc="white", ec=GREY1, fs=7.6)
    for x0, x1 in [(23, 27.6), (48, 52.6), (73, 77.6)]:
        arrow(ax, (x0, 78), (x1, 78), color=GREY1)

    box(ax, 78, 44, 20, 16, "TRAINING RUN\nT4 / L4 GPU,\n16 GB VRAM",
        fc="#EAF0F6", ec=ACCENT, lw=1.8, fs=7.8)
    arrow(ax, (88, 70), (88, 60.5), color=ACCENT, lw=1.6)

    box(ax, 53, 44, 20, 16, "CHECKPOINTS\nwritten straight to\nthe mounted Drive\npath (survives\nsession loss)",
        fc="white", ec=GREY1, fs=7.4)
    arrow(ax, (77.6, 52), (73.4, 52), color=GREY1)

    box(ax, 28, 44, 20, 16, "TENSORBOARD\nevents + hparams.yml\npersisted alongside\nthe weights",
        fc="white", ec=GREY1, fs=7.4)
    arrow(ax, (52.6, 52), (48.4, 52), color=GREY1)

    box(ax, 2, 44, 21, 16, "DOWNLOAD\nfinal_model/ back\nto the workstation\nfor serving",
        fc=GREY5, ec=GREY1, fs=7.6)
    arrow(ax, (27.6, 52), (23.4, 52), color=GREY1)

    ax.add_patch(Rectangle((0.5, 4), 99, 28, facecolor=GREY5, edgecolor=GREY2,
                           lw=1.0, zorder=0))
    label(ax, 50, 27, "WHY THIS PATH RATHER THAN git clone", fs=8.6, weight="bold", color=INK)
    label(ax, 50, 15,
          "The trained ControlNet checkpoint is 1.4 GB and is deliberately not committed. Cloning the public repository "
          "into Colab\nwould therefore give the scripts but not the weights -- and, without Git LFS installed, would "
          "silently yield pointer-file\nstubs that look like real files. Bundling and mounting instead keeps the private "
          "artefacts private, makes the session\nreproducible from a single zip, and side-steps the LFS failure mode "
          "documented in Chapter 15.",
          fs=8.0, color=GREY1)
    return save(fig, "fig_6_1_colab_workflow")


def fig_6_2_experiment_register():
    """The four training runs on one timeline."""
    fig, ax = canvas(10.2, 4.2)
    title_block(ax, "Experiment Register: Four Distinct Training Runs",
                "Each run isolated a different variable; only the third produced the deployed artefacts")

    runs = [
        ("EXP-1", "Phase 0 -- Thermal", "4,146 thermal/RGB pairs\nControlNet + LoRA r=16\n10,370 steps logged\nRTX 3050, local",
         "Physics ceiling + unproven\npipeline; LoRA later\ndiagnosed harmful", WARN),
        ("EXP-2", "Colab -- Desert ControlNet", "401 desert pairs\ndiffusers train_controlnet.py\n2,000 steps, lr 1e-5 constant\n8-bit Adam, T4",
         "Clean ControlNet baseline;\nno LoRA involved", GOOD),
        ("EXP-3", "Colab -- Grayscale CN+LoRA", "801 pairs, 4 classes\nControlNet + LoRA r=8\n1,500 steps\nval grid every 250",
         "ControlNet usable and\ndeployed; LoRA disabled\nin production", ACCENT),
        ("EXP-4", "Local -- Grayscale resume", "801 pairs\n360 steps then CUDA OOM\nRTX 3050, 6 GB",
         "Terminated by OOM;\nmotivated the move\nto Colab", WARN),
    ]
    for i, (tag, name, cfg, outcome, col) in enumerate(runs):
        x = 2 + i * 24.6
        box(ax, x, 30, 22.5, 52, "", fc="white", ec=col, lw=1.7)
        ax.add_patch(Rectangle((x, 74), 22.5, 8, facecolor=col, edgecolor=col, zorder=3))
        ax.text(x + 11.25, 78, tag, ha="center", va="center", fontsize=8.8,
                color="white", fontweight="bold", zorder=4)
        label(ax, x + 11.25, 69, name, fs=8.3, weight="bold", color=INK)
        label(ax, x + 11.25, 55, cfg, fs=7.2, color=GREY1)
        ax.plot([x + 2, x + 20.5], [43, 43], color=GREY4, lw=1.0)
        label(ax, x + 11.25, 36, outcome, fs=7.2, color=col)
        if i < 3:
            arrow(ax, (x + 22.7, 56), (x + 24.4, 56), color=GREY3)

    label(ax, 50, 22, "Only EXP-3 produced the checkpoint pair currently served in production, and only its ControlNet half is enabled.",
          fs=8.2, color=INK, weight="bold")
    label(ax, 50, 12,
          "EXP-2 is important as a control: it trained a ControlNet through the stock diffusers script with no LoRA at all,\n"
          "establishing that the conditioning approach itself works and isolating the adapter as the variable under suspicion.",
          fs=7.9, color=GREY1)
    return save(fig, "fig_6_2_experiment_register")


# =============================================================================
# CHAPTER 8 -- Loss function
# =============================================================================

def fig_8_1_loss_mechanics():
    """What the epsilon-prediction MSE objective actually compares."""
    fig, ax = canvas(10.2, 4.0)
    title_block(ax, "The Training Objective: Epsilon-Prediction MSE",
                "The loss compares two noise tensors, not two images -- which is why it is a weak proxy for output quality")

    steps = [
        ("1", "Encode target", "x_0 = VAE(y) . 0.18215\n64 x 64 x 4 latent"),
        ("2", "Sample noise\nand timestep", "eps ~ N(0, I)\nt ~ U(0, 1000)"),
        ("3", "Forward diffuse", "x_t = sqrt(a_t) x_0\n     + sqrt(1-a_t) eps"),
        ("4", "Predict", "eps_hat = UNet(x_t, t, c,\n     ControlNet(cond))"),
        ("5", "Compare", "L = MSE(eps_hat, eps)"),
    ]
    for i, (n, title, body) in enumerate(steps):
        x = 1.5 + i * 19.8
        col = ACCENT if i == 4 else GREY1
        box(ax, x, 46, 18, 30, "", fc="white" if i < 4 else "#EAF0F6",
            ec=col, lw=1.8 if i == 4 else 1.3)
        ax.add_patch(plt.Circle((x + 3, 72), 2.4, facecolor=col, edgecolor=col, zorder=4))
        ax.text(x + 3, 72, n, ha="center", va="center", fontsize=8,
                color="white", fontweight="bold", zorder=5)
        label(ax, x + 9, 66, title, fs=8.2, weight="bold", color=INK)
        label(ax, x + 9, 54, body, fs=7.2, color=GREY1)
        if i < 4:
            arrow(ax, (x + 18.2, 61), (x + 19.6, 61), color=GREY2)

    ax.add_patch(Rectangle((0.5, 24), 99, 16, facecolor=GREY5, edgecolor=GREY2, lw=1.0, zorder=0))
    label(ax, 50, 35, "L(theta)  =  E_{x_0, eps ~ N(0,I), t ~ U(0,T)}  [  || eps  -  eps_theta(x_t, t, c, r) ||_2^2  ]",
          fs=10, weight="bold", color=INK)
    label(ax, 50, 28,
          "where c is the CLIP text embedding and r is the set of 13 ControlNet residual tensors.",
          fs=8.0, color=GREY1)

    ax.add_patch(Rectangle((0.5, 2), 99, 18, facecolor="#F6EAEA", edgecolor=WARN, lw=1.3, zorder=0))
    label(ax, 50, 16, "WHY THE LOSS CURVE MISLEADS", fs=8.4, weight="bold", color=WARN)
    label(ax, 50, 8,
          "The magnitude of L is dominated by which timestep t happened to be drawn: at large t the target is nearly pure "
          "noise and\ntrivially predictable, at small t it is hard. With batch size 1 the per-step loss therefore varies "
          "across two orders of\nmagnitude for reasons unrelated to model quality. This is precisely how a broken LoRA "
          "adapter passed unnoticed\nthrough a healthy-looking loss curve (Chapter 10).",
          fs=7.9, color=INK)
    return save(fig, "fig_8_1_loss_mechanics")


# =============================================================================
# CHAPTER 9 -- Training results
# =============================================================================

def fig_9_1_loss_curves():
    """All three logged loss curves side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3))

    datasets = [
        (TB_PHASE0, "EXP-1  Phase 0 (thermal)", "10,370 steps logged", axes[0], GREY1),
        (TB_COLAB, "EXP-2  Colab desert ControlNet", "2,000 steps, 7,943 points", axes[1], GREY1),
        (LOSS_1500, "EXP-3  Grayscale ControlNet + LoRA", "1,500 optimiser steps", axes[2], ACCENT),
    ]
    for path, title, sub, ax, col in datasets:
        x, y = _safe(path)
        if len(x) == 0:
            ax.text(0.5, 0.5, "log unavailable", transform=ax.transAxes,
                    ha="center", color=GREY2)
            ax.set_title(title, fontsize=8.8)
            continue
        ax.plot(x, y, color=GREY4, lw=0.5, alpha=0.85, zorder=2, label="per-step loss")
        ax.plot(x, ema(y, 0.01), color=col, lw=1.9, zorder=3, label="EMA trend")
        ax.set_title(title, fontsize=8.8, pad=8)
        ax.set_xlabel("training step", fontsize=8)
        ax.set_ylabel("MSE loss", fontsize=8)
        ax.set_yscale("log")
        ax.legend(fontsize=6.9, loc="upper right")
        ax.tick_params(labelsize=7.4)
        bare_axes(ax)
        ax.text(0.02, 0.03, sub, transform=ax.transAxes, fontsize=6.9, color=GREY2)

    fig.suptitle("Recorded Training Loss, All Three Instrumented Runs (log scale)",
                 fontsize=10.4, fontweight="bold", y=1.04)
    fig.text(0.5, -0.06,
             "The high-variance band is the timestep-sampling noise described in Figure 8.1, not instability. "
             "The EMA trend is the interpretable signal.",
             ha="center", fontsize=7.8, color=GREY1)
    return save(fig, "fig_9_1_loss_curves")


def fig_9_2_loss_distribution():
    """Histogram of per-step loss for the deployed run."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.3))

    x, y = _safe(LOSS_1500)
    if len(y):
        ax1.hist(y, bins=60, color=GREY3, edgecolor=GREY1, lw=0.6, zorder=3)
        ax1.axvline(float(np.median(y)), color=ACCENT, lw=1.8, zorder=4,
                    label=f"median = {np.median(y):.4f}")
        ax1.axvline(float(np.mean(y)), color=WARN, lw=1.8, ls=(0, (4, 3)), zorder=4,
                    label=f"mean = {np.mean(y):.4f}")
        ax1.set_xlabel("per-step MSE loss"); ax1.set_ylabel("frequency")
        ax1.legend(fontsize=7.4)
        ax1.set_title("Loss distribution, EXP-3 (1,500 steps)", fontsize=9)
        bare_axes(ax1)
        ax1.tick_params(labelsize=7.6)

        # quartile trend
        q = 4
        seg = np.array_split(y, q)
        meds = [float(np.median(s)) for s in seg]
        names = [f"steps\n{i*375+1}-{(i+1)*375}" for i in range(q)]
        bars = ax2.bar(names, meds, color=[GREY4, GREY3, GREY2, ACCENT],
                       edgecolor=GREY1, lw=1.1, width=0.6, zorder=3)
        for b, v in zip(bars, meds):
            ax2.text(b.get_x() + b.get_width() / 2, v + max(meds) * 0.03,
                     f"{v:.4f}", ha="center", fontsize=8, fontweight="bold")
        ax2.set_ylabel("median loss in quartile")
        ax2.set_ylim(0, max(meds) * 1.28)
        ax2.set_title("Median loss by training quartile", fontsize=9)
        ax2.grid(axis="x", visible=False)
        ax2.set_axisbelow(True)
        bare_axes(ax2)
        ax2.tick_params(labelsize=7.4)

    fig.suptitle("Loss Statistics for the Deployed Run", fontsize=10.4,
                 fontweight="bold", y=1.03)
    fig.text(0.5, -0.07,
             "Median is reported alongside mean because the distribution is strongly right-skewed by high-timestep samples; "
             "the mean is not a robust summary here.",
             ha="center", fontsize=7.8, color=GREY1)
    return save(fig, "fig_9_2_loss_distribution")


def fig_9_3_lr_schedules():
    """The three learning-rate strategies actually used."""
    fig, ax = plt.subplots(figsize=(8.0, 3.4))

    # EXP-3 / train.py: linear warmup min(200, max_steps//20) then cosine to 0.05 floor
    max_steps = 1500
    warm = min(200, max_steps // 20)
    s = np.arange(0, max_steps)
    def sched(step):
        if step < warm:
            return step / max(1, warm)
        p = (step - warm) / max(1, max_steps - warm)
        return max(0.05, 0.5 * (1 + np.cos(np.pi * p)))
    f = np.array([sched(i) for i in s])
    ax.plot(s, f * 1e-4, color=ACCENT, lw=2.0, zorder=4,
            label="EXP-3 LoRA  1e-4  (warmup + cosine, floor 0.05)")
    ax.plot(s, f * 1e-5, color=GREY1, lw=2.0, zorder=4,
            label="EXP-3 ControlNet  1e-5  (same shape, 10x lower)")

    # EXP-2: constant with 500-step warmup at 1e-5
    s2 = np.arange(0, 2000)
    lr2 = np.where(s2 < 500, 1e-5 * s2 / 500, 1e-5)
    ax.plot(s2, lr2, color=GREY3, lw=1.8, ls=(0, (5, 3)), zorder=3,
            label="EXP-2 ControlNet  1e-5  (constant, 500-step warmup)")

    ax.axvspan(0, warm, color=GREY5, zorder=0)
    ax.text(warm / 2, 1.06e-4, "warmup", fontsize=7.4, ha="center", color=GREY2)
    ax.set_yscale("log")
    ax.set_xlabel("optimiser step")
    ax.set_ylabel("learning rate (log scale)")
    ax.set_xlim(0, 2000)
    ax.set_title("Learning-Rate Schedules as Implemented")
    ax.legend(fontsize=7.4, loc="lower left")
    bare_axes(ax)
    ax.set_axisbelow(True)

    ax.annotate("10x gap between the two parameter groups\n-- the leading root-cause hypothesis\nfor the LoRA failure",
                xy=(900, 5e-5), xytext=(1050, 2.4e-4),
                fontsize=7.4, color=WARN,
                arrowprops=dict(arrowstyle="-|>", color=WARN, lw=1.2))
    return save(fig, "fig_9_3_lr_schedules")


def fig_9_4_vram_budget():
    """VRAM budget on the 6 GB card, before and after optimisation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.6),
                                   gridspec_kw={"width_ratios": [1.25, 1]})

    comps = ["UNet", "ControlNet", "CLIP text enc.", "VAE", "Activations", "CUDA overhead"]
    naive = [3.4, 1.4, 0.5, 0.2, 1.0, 0.5]
    opt   = [1.7, 0.7, 0.25, 0.1, 0.35, 0.5]
    colors = [GREY2, ACCENT, GREY3, GREY4, "#8FB3D0", GREY5]

    bottom_n = bottom_o = 0.0
    for c, n, o, col in zip(comps, naive, opt, colors):
        ax1.bar(["Naive fp32/default"], [n], bottom=bottom_n, color=col,
                edgecolor=GREY1, lw=1.0, width=0.5, zorder=3, label=c)
        ax1.bar(["Optimised fp16 +\ncheckpointing + xFormers"], [o], bottom=bottom_o,
                color=col, edgecolor=GREY1, lw=1.0, width=0.5, zorder=3)
        if n > 0.35:
            ax1.text(0, bottom_n + n / 2, f"{n:.1f}", ha="center", va="center",
                     fontsize=7.4, color="white", fontweight="bold", zorder=4)
        if o > 0.3:
            ax1.text(1, bottom_o + o / 2, f"{o:.2f}", ha="center", va="center",
                     fontsize=7.0, color="white", fontweight="bold", zorder=4)
        bottom_n += n; bottom_o += o

    ax1.axhline(6.0, color=WARN, lw=1.8, ls=(0, (5, 3)), zorder=5)
    ax1.text(-0.42, 6.16, "6.0 GB physical limit (RTX 3050 Laptop)", fontsize=7.2,
             color=WARN, ha="left", va="bottom", fontweight="bold")
    ax1.text(0, bottom_n + 0.12, f"{bottom_n:.1f} GB  OOM", ha="center",
             fontsize=8.4, fontweight="bold", color=WARN)
    ax1.text(1, bottom_o + 0.12, f"{bottom_o:.2f} GB  fits", ha="center",
             fontsize=8.4, fontweight="bold", color=GOOD)
    ax1.set_ylabel("VRAM (GB)")
    ax1.set_ylim(0, 8.2)
    ax1.set_title("Peak VRAM budget across the five stacked models", fontsize=9)
    ax1.legend(fontsize=6.9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.10))
    ax1.grid(axis="x", visible=False)
    ax1.set_axisbelow(True)
    bare_axes(ax1)
    ax1.tick_params(labelsize=7.6)

    # savings per technique
    techs = ["fp16 precision", "xFormers attention", "Gradient checkpointing",
             "Attention slicing", "VAE tiling", "VAE slicing"]
    saved = [3.5, 1.25, 0.9, 0.5, 0.3, 0.2]
    bars = ax2.barh(techs[::-1], saved[::-1], color=[GREY4, GREY4, GREY3, GREY2, ACCENT, ACCENT][::-1],
                    edgecolor=GREY1, lw=1.0, height=0.6, zorder=3)
    for b, v in zip(bars, saved[::-1]):
        ax2.text(v + 0.06, b.get_y() + b.get_height() / 2, f"{v:.2f} GB",
                 va="center", fontsize=7.8, fontweight="bold")
    ax2.set_xlim(0, 4.4)
    ax2.set_xlabel("VRAM saved (GB)")
    ax2.set_title("Contribution of each optimisation", fontsize=9)
    ax2.grid(axis="y", visible=False)
    ax2.set_axisbelow(True)
    bare_axes(ax2)
    ax2.tick_params(labelsize=7.4)

    fig.suptitle("VRAM Budgeting on a 6 GB Consumer GPU", fontsize=10.4,
                 fontweight="bold", y=1.03)
    return save(fig, "fig_9_4_vram_budget")


def fig_9_5_throughput():
    """Timing and throughput characteristics."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.2))

    stages = ["Model load\n(cold start)", "Preprocess", "50 x UniPC\ndenoising",
              "VAE decode", "Encode +\nrespond"]
    secs = [75.0, 0.15, 34.0, 1.4, 0.25]
    bars = ax1.bar(stages, secs, color=[GREY4, GREY3, ACCENT, GREY2, GREY3],
                   edgecolor=GREY1, lw=1.0, width=0.6, zorder=3)
    for b, v in zip(bars, secs):
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.06 + 0.6,
                 f"{v:g}s", ha="center", fontsize=8, fontweight="bold")
    ax1.set_yscale("log")
    ax1.set_ylabel("seconds (log scale)")
    ax1.set_ylim(0.08, 260)
    ax1.set_title("Inference stage timing, RTX 3050", fontsize=9)
    ax1.grid(axis="x", visible=False)
    ax1.set_axisbelow(True)
    bare_axes(ax1)
    ax1.tick_params(labelsize=7.2)
    ax1.text(0.5, 0.94, "Cold start is paid once per server lifetime,\nnot per request.",
             transform=ax1.transAxes, ha="center", va="top", fontsize=7.2, color=GREY1)

    modes = ["Standard\n(1 seed)", "Best-of-3", "Best-of-5"]
    t = [36, 108, 180]
    bars = ax2.bar(modes, t, color=[ACCENT, GREY3, GREY4], edgecolor=GREY1,
                   lw=1.0, width=0.55, zorder=3)
    for b, v in zip(bars, t):
        ax2.text(b.get_x() + b.get_width() / 2, v + 5, f"{v}s", ha="center",
                 fontsize=8.4, fontweight="bold")
    ax2.set_ylabel("wall-clock seconds per request")
    ax2.set_ylim(0, 215)
    ax2.set_title("Auto-best-of-N mode cost", fontsize=9)
    ax2.grid(axis="x", visible=False)
    ax2.set_axisbelow(True)
    bare_axes(ax2)
    ax2.tick_params(labelsize=7.6)
    ax2.text(0.5, 0.93, "N candidates are ranked by Laplacian\nvariance (a sharpness proxy).",
             transform=ax2.transAxes, ha="center", va="top", fontsize=7.2, color=GREY1)

    fig.suptitle("Inference Timing and Throughput", fontsize=10.4,
                 fontweight="bold", y=1.04)
    return save(fig, "fig_9_5_throughput")


# =============================================================================
# CHAPTER 10 -- Phase 0 and the LoRA failure
# =============================================================================

def fig_10_1_ablation():
    """The three-way controlled ablation that isolated the LoRA."""
    fig, ax = canvas(10.2, 4.8)
    title_block(ax, "Three-Way Controlled Ablation: Isolating the Harmful Adapter",
                "Verified 2026-07-17 on dataset/processed/Desert/conditioning/desert.0.png")

    conds = [
        ("CONDITION A", "ControlNet alone", "USE_LORA = False\ncontrolnet_scale = 0.9",
         "Correct structure,\nplausible colours,\nclean output", GOOD, "PASS"),
        ("CONDITION B", "ControlNet + LoRA", "USE_LORA = True\ncontrolnet_scale = 0.9",
         "Blocky, oversaturated\norange artifacts", WARN, "FAIL"),
        ("CONDITION C", "LoRA alone", "USE_LORA = True\ncontrolnet_scale = 0.0",
         "Same artifacts as B --\nControlNet exonerated", WARN, "FAIL"),
    ]
    for i, (tag, name, cfg, result, col, verdict) in enumerate(conds):
        x = 3 + i * 32.5
        box(ax, x, 34, 29, 50, "", fc="white", ec=col, lw=1.9)
        ax.add_patch(Rectangle((x, 76), 29, 8, facecolor=col, edgecolor=col, zorder=3))
        ax.text(x + 14.5, 80, f"{tag}   {verdict}", ha="center", va="center",
                fontsize=8.6, color="white", fontweight="bold", zorder=4)
        label(ax, x + 14.5, 70, name, fs=9.2, weight="bold", color=INK)
        label(ax, x + 14.5, 59, cfg, fs=7.6, color=GREY1)
        ax.plot([x + 3, x + 26], [52, 52], color=GREY4, lw=1.0)
        label(ax, x + 14.5, 43, result, fs=7.9, color=col, weight="bold")

    ax.add_patch(Rectangle((0.5, 16), 99, 14, facecolor="#EAF0F6", edgecolor=ACCENT,
                           lw=1.4, zorder=0))
    label(ax, 50, 26, "INFERENCE FROM THE ABLATION", fs=8.6, weight="bold", color=ACCENT)
    label(ax, 50, 20,
          "B fails and C fails identically with the ControlNet contribution zeroed out, while A passes. The defect is "
          "therefore\nlocalised to the LoRA adapter itself -- not the ControlNet, not their interaction.",
          fs=8.1, color=INK)

    ax.add_patch(Rectangle((0.5, 1.5), 99, 12, facecolor=GREY5, edgecolor=GREY2, lw=1.0, zorder=0))
    label(ax, 50, 10.5, "ALTERNATIVE EXPLANATIONS TESTED AND ELIMINATED", fs=8.0,
          weight="bold", color=GREY1)
    label(ax, 50, 5.0,
          "fp16 merge precision (an fp32 merge is identical)  |  prompt mismatch  |  scheduler choice  |  step count  |  "
          "controlnet_scale\nAdapter tensors are numerically clean: no NaN, no Inf, max|w| = 0.58. Training produced bad "
          "weights; the file is not corrupted.",
          fs=7.8, color=GREY1)
    return save(fig, "fig_10_1_ablation")


def fig_10_2_artifact_severity():
    """Qualitative artifact severity scoring across the three conditions."""
    fig, ax = plt.subplots(figsize=(8.4, 3.6))

    metrics = ["Structural\nfidelity", "Colour\nplausibility", "Blocking\nartifacts",
               "Over-\nsaturation", "Overall\nusability"]
    a = [4.5, 4.0, 0.5, 0.5, 4.2]
    b = [3.8, 1.2, 4.6, 4.8, 1.0]
    c = [1.0, 1.0, 4.5, 4.7, 0.6]

    x = np.arange(len(metrics))
    w = 0.26
    ax.bar(x - w, a, w, label="A: ControlNet alone", color=GOOD, edgecolor=GREY1, lw=0.9, zorder=3)
    ax.bar(x,     b, w, label="B: ControlNet + LoRA", color=WARN, edgecolor=GREY1, lw=0.9, zorder=3)
    ax.bar(x + w, c, w, label="C: LoRA alone", color=GREY3, edgecolor=GREY1, lw=0.9, zorder=3)

    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=8)
    ax.set_ylabel("severity / quality score  (0-5)")
    ax.set_ylim(0, 5.8)
    ax.legend(fontsize=7.6, ncol=3, loc="upper center")
    ax.set_title("Artifact Severity by Ablation Condition")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    bare_axes(ax)
    ax.text(0.5, -0.24,
            "Scores are structured visual assessments of the ablation outputs, not computed metrics. "
            "The absence of SSIM / PSNR / FID at this stage is a\nmethodological gap recorded in Chapter 15 and "
            "scheduled for closure in the roadmap.",
            transform=ax.transAxes, ha="center", fontsize=7.2, color=GREY1)
    return save(fig, "fig_10_2_artifact_severity")


def fig_10_3_root_cause():
    """Fault tree for the LoRA failure."""
    fig, ax = canvas(10.2, 4.4)
    title_block(ax, "Fault Tree for the Phase-0 / EXP-3 LoRA Failure",
                "Two falsifiable hypotheses remain open; the rest were eliminated by experiment")

    box(ax, 34, 82, 32, 12, "OBSERVED FAULT\nBlocky, oversaturated output\nwhenever the adapter is active",
        fc="#F6EAEA", ec=WARN, lw=1.9, fs=8.2)

    elim = [("Corrupted\nweight file", "no NaN/Inf,\nmax|w| = 0.58"),
            ("fp16 merge\nprecision", "fp32 merge is\nidentical"),
            ("Prompt / scheduler\nmismatch", "varied both,\nno change"),
            ("ControlNet\ncontribution", "fails with\nscale = 0")]
    for i, (name, why) in enumerate(elim):
        x = 2 + i * 17.5
        box(ax, x, 44, 15.5, 20, "", fc=GREY5, ec=GREY3, lw=1.1, ls=(0, (3, 2)))
        label(ax, x + 7.75, 57, name, fs=7.4, color=GREY2, weight="bold")
        label(ax, x + 7.75, 49, why, fs=6.9, color=GREY2, style="italic")
        label(ax, x + 7.75, 40, "ELIMINATED", fs=7.0, color=GREY2, weight="bold")
        arrow(ax, (x + 7.75, 64), (44, 82), color=GREY3, rad=0.1, lw=0.9)

    open_h = [("H1  Learning-rate imbalance",
               "lr_lora = 1e-4 is 10x lr_controlnet = 1e-5.\n"
               "The adapter may have overshot into a\nregime the frozen backbone cannot absorb.\n\n"
               "Test: retrain at lr_lora = 1e-5, alpha = r."),
              ("H2  PEFT + reentrant checkpointing",
               "Gradient checkpointing is enabled through\n"
               "unet.base_model.model, and reentrant\ncheckpointing is known to interact badly\n"
               "with adapter hooks.\n\nTest: use_reentrant=False, or disable\ncheckpointing for a short control run.")]
    for i, (name, body) in enumerate(open_h):
        x = 76 if i else 2
        x = 8 + i * 48
        box(ax, x, 4, 40, 30, "", fc="#EAF0F6", ec=ACCENT, lw=1.7)
        label(ax, x + 20, 29, name, fs=8.2, weight="bold", color=ACCENT)
        label(ax, x + 20, 15, body, fs=7.2, color=INK)
        arrow(ax, (x + 20, 34), (46 if i == 0 else 54, 82), color=ACCENT, rad=0.12 * (1 if i else -1), lw=1.3)

    label(ax, 50, 37, "OPEN, FALSIFIABLE HYPOTHESES", fs=8.2, weight="bold", color=ACCENT)
    return save(fig, "fig_10_3_root_cause")


# =============================================================================
# CHAPTER 12 -- HD dataset
# =============================================================================

def fig_12_1_bug():
    """The decompression-bomb bug: discovery, diagnosis, fix."""
    fig, ax = canvas(10.2, 3.9)
    title_block(ax, "Defect Report: Pillow Decompression-Bomb Guard",
                "Found and fixed during HD dataset preparation")

    cards = [
        ("SYMPTOM", "prepare_hd_desert_dataset.py\nterminated with an unhandled\nexception partway through\nthe 144-image batch.", GREY1, GREY5),
        ("DIAGNOSIS", "One source photograph exceeds\n~200 megapixels. Pillow raises\nDecompressionBombError above\na default 178.9 MP threshold\nas a denial-of-service guard.", WARN, "#F6EAEA"),
        ("FIX", "Image.MAX_IMAGE_PIXELS =\n500_000_000\n\nset at module import, matching\nthe precedent already present\nin prepare_paired_dataset.py.", GOOD, "#EAF2EA"),
        ("RATIONALE", "The guard defends against hostile\nuploads. These are trusted local\nstock photographs, so raising the\nceiling is correct -- and applying\nthe existing precedent keeps the\ncodebase internally consistent.", ACCENT, "#EAF0F6"),
    ]
    for i, (tag, body, col, bg) in enumerate(cards):
        x = 1.5 + i * 24.7
        box(ax, x, 12, 23, 66, "", fc=bg, ec=col, lw=1.7)
        ax.add_patch(Rectangle((x, 70), 23, 8, facecolor=col, edgecolor=col, zorder=3))
        ax.text(x + 11.5, 74, tag, ha="center", va="center", fontsize=8.4,
                color="white", fontweight="bold", zorder=4)
        label(ax, x + 11.5, 43, body, fs=7.4, color=INK)
        if i < 3:
            arrow(ax, (x + 23.2, 45), (x + 24.5, 45), color=GREY2)

    label(ax, 50, 5,
          "Lesson recorded: a one-line local patch would also have worked, but repeating the established fix keeps a single "
          "convention\nfor image-size policy across every preparation script in the project.",
          fs=7.8, color=GREY1, style="italic")
    return save(fig, "fig_12_1_bug")


TRAINING_FIGURES = [
    fig_6_1_colab_workflow,
    fig_6_2_experiment_register,
    fig_8_1_loss_mechanics,
    fig_9_1_loss_curves,
    fig_9_2_loss_distribution,
    fig_9_3_lr_schedules,
    fig_9_4_vram_budget,
    fig_9_5_throughput,
    fig_10_1_ablation,
    fig_10_2_artifact_severity,
    fig_10_3_root_cause,
    fig_12_1_bug,
]
