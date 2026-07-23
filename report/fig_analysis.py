"""
fig_analysis.py -- Chapters 13-17 figures (engineering contributions, model
comparison, challenges, scaling roadmap, future scope).
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

from figures import (
    canvas, box, arrow, label, title_block, save, bare_axes,
    ACCENT, WARN, GOOD, INK, GREY1, GREY2, GREY3, GREY4, GREY5,
)


# =============================================================================
# CHAPTER 13 -- Engineering contributions
# =============================================================================

def fig_13_1_contribution_map():
    """Honest separation of pretrained components from original engineering."""
    fig, ax = canvas(10.2, 5.4)
    title_block(ax, "Provenance Map: Pretrained Components versus Original Engineering",
                "Nothing in the left column is claimed as original work")

    label(ax, 24, 90, "USED AS-IS  (not my work)", fs=9.2, weight="bold", color=GREY1)
    label(ax, 74, 90, "BUILT FOR THIS PROJECT", fs=9.2, weight="bold", color=ACCENT)
    ax.plot([49.5, 49.5], [4, 87], color=GREY3, lw=1.2, ls=(0, (4, 3)))

    used = [
        ("Stable Diffusion v1.5", "860M-parameter UNet, VAE and\nnoise schedule; CompVis / RunwayML"),
        ("ControlNet architecture", "Zhang, Rao and Agrawala (2023);\nzero-conv residual injection design"),
        ("LoRA / PEFT", "Hu et al. (2021); low-rank adapter\nformulation and the peft implementation"),
        ("CLIP ViT-L/14", "OpenAI text encoder, used frozen"),
        ("diffusers / transformers", "HuggingFace model and scheduler\nimplementations, UniPC sampler"),
    ]
    for i, (name, desc) in enumerate(used):
        y = 76 - i * 14.6
        box(ax, 2, y, 45, 12.4, "", fc=GREY5, ec=GREY3, lw=1.1)
        label(ax, 5, y + 8.2, name, fs=8.4, weight="bold", color=GREY1, ha="left")
        label(ax, 5, y + 3.4, desc, fs=7.2, color=GREY2, ha="left")

    mine = [
        ("Non-standard conditioning adaptation", "ControlNet conditioned on raw intensity rather\nthan canny/depth/pose -- no published recipe"),
        ("Custom training loop", "Dual-LR parameter groups, independently\nresumable ControlNet and LoRA checkpoints"),
        ("Multi-source data engineering", "Four classes unified behind one manifest schema;\ndedup, two-pass rename, verification pass"),
        ("Controlled failure diagnosis", "Three-way ablation isolating a harmful adapter;\nalternatives eliminated experimentally"),
        ("6 GB systems engineering", "fp16, checkpointing, xFormers, accumulation,\nattention/VAE slicing -- each a reasoned trade-off"),
        ("Served production system", "FastAPI with async load and health gating,\nbest-of-N selection, web frontend"),
    ]
    for i, (name, desc) in enumerate(mine):
        y = 76 - i * 12.2
        box(ax, 52, y, 46, 10.4, "", fc="#EAF0F6", ec=ACCENT, lw=1.5)
        label(ax, 55, y + 6.9, name, fs=8.2, weight="bold", color=ACCENT, ha="left")
        label(ax, 55, y + 2.6, desc, fs=7.1, color=INK, ha="left")

    ax.add_patch(Rectangle((0.5, 0.5), 99, 8, facecolor=GREY5, edgecolor=GREY2, lw=1.0, zorder=0))
    label(ax, 50, 4.5,
          "The contribution is integration, adaptation and diagnosis -- not novel architecture. "
          "That distinction is stated deliberately and is not a hedge.",
          fs=8.2, color=INK, weight="bold")
    return save(fig, "fig_13_1_contribution_map")


# =============================================================================
# CHAPTER 14 -- Model comparison
# =============================================================================

_APPROACHES = [
    ("Direct CNN regression",      [1.2, 4.7, 4.6, 1.5, 4.8, 4.6]),
    ("Autoencoder",                [1.5, 4.5, 4.4, 1.8, 4.7, 4.4]),
    ("U-Net (standalone)",         [2.2, 4.3, 4.0, 2.0, 4.4, 4.2]),
    ("Pix2Pix (cGAN)",             [3.5, 2.0, 3.2, 2.2, 3.6, 3.4]),
    ("CycleGAN",                   [3.0, 1.6, 2.6, 3.8, 3.2, 3.0]),
    ("Diffusion from scratch",     [4.6, 4.0, 0.6, 2.4, 0.7, 1.4]),
    ("Transformer / DiT",          [4.8, 4.0, 0.4, 2.2, 0.5, 1.0]),
    ("SD + ControlNet + LoRA",     [4.5, 4.4, 4.3, 3.4, 4.5, 2.8]),
]
_AXES = ["Output\nquality", "Training\nstability", "Compute\nefficiency",
         "Tolerance to\nmisalignment", "Data\nefficiency", "Implementation\nsimplicity"]

# Axis weights reflect what actually constrained this project. An unweighted mean
# would rank a trivial CNN baseline near the top purely on cheapness and
# simplicity, which would misrepresent the decision that was actually made.
_WEIGHTS = np.array([0.30, 0.15, 0.20, 0.05, 0.20, 0.10])


def fig_14_1_radar():
    """Radar chart comparing candidate approaches."""
    fig = plt.figure(figsize=(9.4, 4.6))
    ax = fig.add_subplot(121, polar=True)

    n = len(_AXES)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    show = [0, 3, 5, 7]
    styles = [(GREY3, (0, (3, 2)), 1.4), (GREY1, (0, (5, 2)), 1.4),
              (GREY2, (0, (1, 1.5)), 1.4), (ACCENT, "-", 2.6)]
    for idx, (si, (col, ls, lw)) in enumerate(zip(show, styles)):
        name, vals = _APPROACHES[si]
        v = vals + vals[:1]
        ax.plot(angles, v, color=col, lw=lw, ls=ls, label=name, zorder=3 + idx)
        if si == 7:
            ax.fill(angles, v, color=ACCENT, alpha=0.13, zorder=2)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(_AXES, fontsize=7.2)
    ax.set_ylim(0, 5)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_yticklabels(["1", "2", "3", "4", "5"], fontsize=6.6, color=GREY2)
    ax.grid(color=GREY4, lw=0.7)
    ax.spines["polar"].set_color(GREY3)
    ax.set_title("Profile comparison  (5 = best)", fontsize=9, pad=18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=7.0,
              frameon=False, ncol=2, columnspacing=1.0)

    # aggregate bar
    ax2 = fig.add_subplot(122)
    names = [a[0] for a in _APPROACHES]
    totals = [float(np.dot(a[1], _WEIGHTS)) for a in _APPROACHES]
    order = np.argsort(totals)
    cols = [ACCENT if names[i] == "SD + ControlNet + LoRA" else GREY3 for i in order]
    bars = ax2.barh([names[i] for i in order], [totals[i] for i in order],
                    color=cols, edgecolor=GREY1, lw=1.0, height=0.62, zorder=3)
    for b, i in zip(bars, order):
        ax2.text(totals[i] + 0.06, b.get_y() + b.get_height() / 2,
                 f"{totals[i]:.2f}", va="center", fontsize=7.8, fontweight="bold")
    ax2.set_xlim(0, 5.0)
    ax2.set_xlabel("weighted score across all six axes")
    ax2.set_title("Aggregate suitability for this project's constraints", fontsize=9, pad=14)
    ax2.grid(axis="y", visible=False)
    ax2.set_axisbelow(True)
    bare_axes(ax2)
    ax2.tick_params(labelsize=7.4)

    fig.suptitle("Comparison of Candidate Approaches", fontsize=10.6,
                 fontweight="bold", y=1.02)
    fig.text(0.5, -0.14,
             "Scores are the author's structured judgement against this project's specific constraints "
             "(single 6 GB GPU, hundreds-to-low-thousands of paired images), not published\nbenchmark results. "
             "Axis weights: output quality 0.30, compute efficiency 0.20, data efficiency 0.20, training stability 0.15, "
             "implementation simplicity 0.10, misalignment\ntolerance 0.05. The ranking is a decision record, "
             "not a claim about these approaches in general.",
             ha="center", fontsize=7.2, color=GREY1)
    return save(fig, "fig_14_1_radar")


def fig_14_2_tradeoff():
    """Data requirement versus achievable quality, with feasibility region."""
    fig, ax = plt.subplots(figsize=(8.2, 4.2))

    pts = [
        ("Direct CNN",            3_000,   1.6, GREY3),
        ("Autoencoder",           5_000,   1.8, GREY3),
        ("U-Net",                10_000,   2.4, GREY3),
        ("Pix2Pix",             30_000,   3.6, GREY2),
        ("CycleGAN",            50_000,   3.1, GREY2),
        ("Diffusion from scratch", 5_000_000, 4.6, WARN),
        ("Transformer / DiT",  50_000_000, 4.8, WARN),
        ("SD + ControlNet + LoRA", 800,     4.4, ACCENT),
    ]
    ax.axvspan(100, 2_000, color="#EAF0F6", zorder=0)
    ax.text(430, 0.55, "Data actually\navailable\n(801 + 144 pairs)", fontsize=7.6,
            color=ACCENT, ha="center", fontweight="bold")

    for name, x, y, col in pts:
        big = col == ACCENT
        ax.scatter([x], [y], s=200 if big else 95, color=col,
                   edgecolor=GREY1, lw=1.3 if big else 0.9, zorder=4,
                   marker="D" if big else "o")
        ax.annotate(name, (x, y), textcoords="offset points",
                    xytext=(0, 15 if not big else 18), ha="center",
                    fontsize=7.6, color=col if big else GREY1,
                    fontweight="bold" if big else "normal", zorder=5)

    ax.set_xscale("log")
    ax.set_xlabel("Approximate paired training images required to reach the plotted quality (log scale)")
    ax.set_ylabel("Achievable output quality  (0-5)")
    ax.set_xlim(150, 2e8)
    ax.set_ylim(0, 5.6)
    ax.set_title("Data Requirement versus Achievable Quality")
    ax.set_axisbelow(True)
    bare_axes(ax)
    ax.tick_params(labelsize=7.8)
    ax.annotate("Pretraining transfers the data requirement\noff this project's budget and onto\n"
                "LAION-scale pretraining already paid for",
                xy=(900, 4.4), xytext=(9_000, 2.4),
                fontsize=7.6, color=ACCENT,
                arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.4))
    return save(fig, "fig_14_2_tradeoff")


# =============================================================================
# CHAPTER 15 -- Challenges
# =============================================================================

def fig_15_1_challenge_matrix():
    """Severity versus resolution status for every engineering challenge."""
    fig, ax = plt.subplots(figsize=(9.2, 4.6))

    items = [
        ("VRAM OOM on 6 GB", 5, 4, "resolved"),
        ("Harmful LoRA adapter", 5, 3, "mitigated"),
        ("Non-standard conditioning", 4, 3, "mitigated"),
        ("Physics ceiling (thermal)", 5, 1, "inherent"),
        ("SSL_CERT_FILE breakage", 4, 5, "resolved"),
        ("Git-LFS pointer stubs", 3, 5, "resolved"),
        ("Windows DataLoader spawn", 3, 5, "resolved"),
        ("Decompression-bomb crash", 3, 5, "resolved"),
        ("No SSIM / PSNR / FID", 4, 2, "open"),
        ("VAE tiling absent in server", 4, 2, "open"),
        ("Train/inference prompt drift", 3, 3, "mitigated"),
        ("Multi-source normalisation", 3, 5, "resolved"),
    ]
    colmap = {"resolved": GOOD, "mitigated": ACCENT, "open": WARN, "inherent": GREY2}
    rng = np.random.default_rng(3)
    for name, sev, res, status in items:
        jx = rng.uniform(-0.13, 0.13); jy = rng.uniform(-0.13, 0.13)
        ax.scatter([res + jx], [sev + jy], s=135, color=colmap[status],
                   edgecolor=GREY1, lw=1.0, zorder=4)
        ax.annotate(name, (res + jx, sev + jy), textcoords="offset points",
                    xytext=(0, 13), ha="center", fontsize=7.1, color=GREY1, zorder=5)

    ax.set_xlim(0.3, 5.9); ax.set_ylim(0.3, 5.9)
    ax.set_xticks(range(1, 6)); ax.set_yticks(range(1, 6))
    ax.set_xticklabels(["1\ninherent", "2\nopen", "3\npartial", "4\nworked around", "5\nfully fixed"],
                       fontsize=7.4)
    ax.set_yticklabels(["1\nminor", "2", "3\nmoderate", "4", "5\ncritical"], fontsize=7.4)
    ax.set_xlabel("Resolution status")
    ax.set_ylabel("Severity")
    ax.axhspan(4.5, 5.9, color="#FBF2F2", zorder=0)
    ax.axvspan(0.3, 2.5, color="#FBF2F2", zorder=0)
    ax.set_title("Engineering Challenge Register: Severity against Resolution Status")
    ax.set_axisbelow(True)
    bare_axes(ax)

    handles = [plt.Line2D([], [], marker="o", ls="", color=c, markeredgecolor=GREY1,
                          markersize=8, label=k) for k, c in colmap.items()]
    ax.legend(handles=handles, fontsize=7.4, loc="lower left", ncol=2)
    ax.text(0.99, 0.02, "Shaded bands mark items that are either critical\nor not yet resolved: the honest backlog.",
            transform=ax.transAxes, ha="right", fontsize=7.2, color=GREY1)
    return save(fig, "fig_15_1_challenge_matrix")


# =============================================================================
# CHAPTER 16 -- Scaling roadmap
# =============================================================================

def fig_16_1_roadmap():
    """Six-step roadmap from grayscale prototype to thermal solution."""
    fig, ax = canvas(10.2, 5.6)
    title_block(ax, "Scaling Roadmap: Grayscale Prototype to Thermal Solution",
                "Six steps, of which one is complete and one is in progress")

    steps = [
        ("STEP 1", "Prove pipeline mechanics",
         "Validate the dataset schema, training loop,\ncheckpoint hygiene and LoRA sizing on\ngrayscale, where ambiguity is minimal\nand data is free.",
         "COMPLETE", GOOD),
        ("STEP 2", "Push fidelity with better data",
         "Train the same unchanged pipeline on the\n144-pair HD desert set, demonstrating that\nquality scales with data quality alone.",
         "IN PROGRESS", ACCENT),
        ("STEP 3", "Reintroduce thermal data",
         "Revisit the 4,146-pair Phase-0 set, or adopt\na public thermal-visible benchmark, using the\nhardened pipeline and corrected LoRA recipe.",
         "PLANNED", GREY2),
        ("STEP 4", "Two-channel ControlNet",
         "Condition on grayscale (for sharp structure)\nAND thermal (for physical semantics) together,\nattacking the one-to-many ambiguity directly.",
         "PLANNED", GREY2),
        ("STEP 5", "Close the rigour gaps",
         "Add SSIM / PSNR / FID, merge LoRA at serve\ntime, enable VAE tiling in the production\nloader, enforce prompt consistency.",
         "PLANNED", GREY2),
        ("STEP 6", "Real dual-sensor capture",
         "Solve registration via a calibrated rig, or\nsynthesise aligned thermal from RGB + depth\nto scale pairs without new hardware.",
         "PLANNED", GREY2),
    ]
    for i, (tag, name, body, status, col) in enumerate(steps):
        y = 78 - i * 12.6
        ax.add_patch(Circle((7, y + 4), 3.4, facecolor=col, edgecolor=col, zorder=4))
        ax.text(7, y + 4, str(i + 1), ha="center", va="center", fontsize=9.5,
                color="white", fontweight="bold", zorder=5)
        if i < 5:
            ax.plot([7, 7], [y - 0.2, y - 8.4], color=GREY3, lw=1.6, zorder=1)

        box(ax, 13, y - 1, 62, 10.5, "", fc="#EAF0F6" if col == ACCENT else "white",
            ec=col, lw=1.8 if col in (ACCENT, GOOD) else 1.2)
        label(ax, 15, y + 6.6, name, fs=8.8, weight="bold", color=INK, ha="left")
        label(ax, 15, y + 2.2, body, fs=7.1, color=GREY1, ha="left")

        ax.add_patch(Rectangle((78, y + 1.4), 19, 6, facecolor=col, edgecolor=col, zorder=3))
        ax.text(87.5, y + 4.4, status, ha="center", va="center", fontsize=7.6,
                color="white", fontweight="bold", zorder=4)

    ax.add_patch(Rectangle((0.5, 0.5), 99, 9, facecolor=GREY5, edgecolor=GREY2, lw=1.0, zorder=0))
    label(ax, 50, 6.6, "END STATE", fs=8.4, weight="bold", color=INK)
    label(ax, 50, 2.8,
          "thermal image  ->  two-channel ControlNet (thermal + optional visible structure)  ->  SD UNet with a validated "
          "LoRA  ->  photorealistic RGB,\nserved through the FastAPI and frontend stack that already exists today.",
          fs=7.9, color=GREY1)
    return save(fig, "fig_16_1_roadmap")


def fig_16_2_two_channel():
    """The proposed two-channel conditioning upgrade."""
    fig, ax = canvas(10.2, 3.6)
    title_block(ax, "Proposed Step 4: Two-Channel Conditioning",
                "Structure from the visible band, semantics from the thermal band")

    box(ax, 3, 56, 22, 22, "VISIBLE / NIR GRAYSCALE\n\nSharp edges, texture,\nhigh spatial frequency\n-- what thermal lacks",
        fc=GREY5, ec=GREY1, fs=7.8)
    box(ax, 3, 20, 22, 22, "THERMAL\n\nPhysical semantics:\na warm body against\na cool wall of the\nsame apparent tone",
        fc="#F6EAEA", ec=WARN, lw=1.5, fs=7.8)

    box(ax, 33, 38, 22, 24, "REGISTRATION\n\nCross-spectral feature\nmatching or mutual\ninformation alignment\n\n(the hard part)",
        fc="white", ec=WARN, lw=1.6, fs=7.6)
    arrow(ax, (25.5, 67), (33, 56), color=GREY1, rad=0.12)
    arrow(ax, (25.5, 31), (33, 44), color=WARN, rad=-0.12)

    box(ax, 62, 38, 22, 24, "TWO-CHANNEL\nCONTROLNET\n\nstacked conditioning\ntensor; structure and\nheat jointly constrain\nthe generation",
        fc="#EAF0F6", ec=ACCENT, lw=1.9, fs=7.6)
    arrow(ax, (55.5, 50), (62, 50), color=ACCENT, lw=1.6)

    box(ax, 88, 42, 10, 16, "RGB\noutput", fc=GREY4, ec=GREY1, fs=7.8)
    arrow(ax, (84.5, 50), (88, 50), color=ACCENT, lw=1.6)

    label(ax, 50, 12,
          "Rationale: given only thermal the model invents texture; given only grayscale it invents colour. Given both, it is "
          "constrained on\nboth axes at once -- the model knows where the edges are and what kind of object is emitting.",
          fs=8.0, color=INK)
    label(ax, 50, 3.5,
          "Registration remains the dominant risk: two physically separate lenses produce parallax that is difficult to "
          "eliminate for close, dynamic scenes.",
          fs=7.7, color=WARN, style="italic")
    return save(fig, "fig_16_2_two_channel")


# =============================================================================
# CHAPTER 17 -- Future scope
# =============================================================================

def fig_17_1_future_scope():
    """Future work grouped into four workstreams."""
    fig, ax = canvas(10.2, 4.6)
    title_block(ax, "Future Scope by Workstream", None, y=95)

    streams = [
        ("MODEL", ACCENT, [
            "Migrate to SDXL for native 1024x1024",
            "Evaluate Flux / DiT transformer backbones",
            "Retrain LoRA under the corrected recipe",
            "Two-channel thermal + visible ControlNet",
        ]),
        ("DATA", GREY1, [
            "Scale HD pairs from 144 to several thousand",
            "Public thermal-visible benchmark adoption",
            "Learned captioning to replace HSV heuristics",
            "Synthetic thermal from RGB + depth",
        ]),
        ("EVALUATION", WARN, [
            "SSIM, PSNR and FID in the training loop",
            "Held-out perceptual study",
            "Per-class quality breakdown",
            "Regression suite across checkpoints",
        ]),
        ("DEPLOYMENT", GOOD, [
            "Merge LoRA and enable VAE tiling at serve time",
            "ONNX / TensorRT export for real-time inference",
            "Edge deployment (Jetson-class hardware)",
            "Mobile client and batch video pipeline",
        ]),
    ]
    for i, (name, col, items) in enumerate(streams):
        x = 1.5 + i * 24.7
        box(ax, x, 8, 23, 76, "", fc="white", ec=col, lw=1.7)
        ax.add_patch(Rectangle((x, 76), 23, 8, facecolor=col, edgecolor=col, zorder=3))
        ax.text(x + 11.5, 80, name, ha="center", va="center", fontsize=8.8,
                color="white", fontweight="bold", zorder=4)
        for j, it in enumerate(items):
            y = 66 - j * 15
            ax.add_patch(Circle((x + 3, y + 3.4), 1.0, facecolor=col,
                                edgecolor=col, zorder=4))
            label(ax, x + 5.4, y + 3.4, it, fs=7.2, color=INK, ha="left")
    return save(fig, "fig_17_1_future_scope")


ANALYSIS_FIGURES = [
    fig_13_1_contribution_map,
    fig_14_1_radar,
    fig_14_2_tradeoff,
    fig_15_1_challenge_matrix,
    fig_16_1_roadmap,
    fig_16_2_two_channel,
    fig_17_1_future_scope,
]


# =============================================================================
# Runner
# =============================================================================

def build_all():
    from fig_concepts import CONCEPT_FIGURES
    from fig_system import SYSTEM_FIGURES
    from fig_training import TRAINING_FIGURES

    print("Generating figures...")
    for fn in CONCEPT_FIGURES + SYSTEM_FIGURES + TRAINING_FIGURES + ANALYSIS_FIGURES:
        fn()
    print("Done.")


if __name__ == "__main__":
    build_all()
