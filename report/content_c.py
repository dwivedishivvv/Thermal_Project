"""
content_c.py -- Chapters 13 to 19:
Engineering contributions, model comparison, challenges, scaling roadmap,
future scope, conclusion, references.
"""

from __future__ import annotations

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

from report_builder import (
    h1, h2, h3, para, rich, bullets, numbered, code_block, callout,
    figure, table, BLACK,
)


# =============================================================================
# CHAPTER 13
# =============================================================================

def chapter_13(doc):
    h1(doc, "13", "Engineering Contributions")

    para(doc,
         "This chapter answers the question that any competent reviewer will ask: did this project build "
         "something, or did it assemble pretrained components? The answer is given plainly, because an "
         "inflated claim would not survive a single technical follow-up question, and because the honest "
         "answer is defensible on its own terms.")

    h2(doc, "13.1", "The Direct Answer")

    callout(doc, "Stated without hedging",
            "The Stable Diffusion v1.5 weights, the ControlNet architecture and the LoRA technique are "
            "not original to this project. No novel neural architecture is proposed and none is claimed. "
            "What is original is everything required to make those components work together, correctly, "
            "on a task they were not designed for, under a hard resource constraint, as a deployed "
            "system — together with the experimental discipline that identified when one of them was "
            "failing.", kind="info")

    figure(doc, "fig_13_1_contribution_map", 13,
           "Provenance map separating components used as-is from engineering contributed by this "
           "project.", width_cm=15.4)

    h2(doc, "13.2", "Components Used As-Is")

    table(doc, 13, "Pretrained and third-party components, with attribution.",
          ["Component", "Origin", "Used how"],
          [
              ["Stable Diffusion v1.5", "CompVis / RunwayML / Stability AI",
               "UNet, VAE and noise schedule; UNet frozen, VAE frozen"],
              ["ControlNet architecture", "Zhang, Rao and Agrawala (2023)",
               "Architecture and zero-convolution design; weights retrained here"],
              ["LoRA", "Hu et al. (2021)",
               "Low-rank adapter formulation, via the PEFT implementation"],
              ["CLIP ViT-L/14", "OpenAI (Radford et al., 2021)",
               "Text encoder, frozen throughout"],
              ["diffusers, transformers, peft", "HuggingFace",
               "Model implementations, schedulers, adapter management"],
              ["UniPC sampler", "Zhao et al. (2023)", "Inference-time sampler"],
              ["PyTorch, xFormers", "Meta AI and contributors", "Framework and efficient attention"],
          ],
          widths=[3.6, 4.4, 7.4], font_size=8.6)

    h2(doc, "13.3", "Original Engineering")

    h3(doc, "13.3.1", "A Non-Default Conditioning Adaptation")

    para(doc,
         "ControlNet ships with recipes for canny edges, depth, pose and segmentation. Conditioning on "
         "raw grayscale or thermal intensity is not among them. As set out in Section 5.5, making that "
         "adaptation required understanding what ControlNet's residual-injection mechanism does "
         "structurally in order to have a principled reason for expecting transfer to a new modality, "
         "and then validating that expectation empirically. There was no recipe to copy. The measured "
         "structural fidelity reported in Chapter 11 is the evidence that the adaptation works.")

    h3(doc, "13.3.2", "A Training Pipeline Built for Actual Constraints")

    para(doc,
         "The training loop is written from scratch rather than adapted from the standard diffusers "
         "example, because several of its properties are not available there.")

    bullets(doc, [
        ("Dual learning-rate parameter groups.  ",
         "ControlNet and the adapter are solving different problems and are configured accordingly — a "
         "decision that Chapter 10 subjects to critical scrutiny, but a deliberate one."),
        ("Independently resumable sub-models.  ",
         "The single most consequential design decision in the project. It is what allowed a trained "
         "ControlNet to be retained when its companion adapter had to be abandoned."),
        ("Class-balanced validation sampling.  ",
         "Prevents a multi-class manifest from silently validating only on whichever class appears "
         "first, an instrumentation failure that would be nearly invisible after the fact."),
        ("Portable relative paths.  ",
         "The same manifest file runs unmodified on a Windows workstation and a Colab Linux runtime."),
        ("Multi-stage weight resolution.  ",
         "Local weights are used when genuinely present, detected by looking for actual weight files "
         "rather than configuration files, with a documented fallback to the hub."),
    ])

    h3(doc, "13.3.3", "Diagnosing a Real Failure by Controlled Experiment")

    para(doc,
         "The adapter fault was not resolved by retraining until the output looked better. It was "
         "isolated by a three-way ablation, six alternative explanations were eliminated by direct test, "
         "and two falsifiable hypotheses were left on record in the codebase itself. This is ordinary "
         "scientific method, applied to a system whose internals are not directly inspectable. It is "
         "also, in practice, the part of the work that a tutorial-derived project is least likely to "
         "contain.")

    h3(doc, "13.3.4", "Data Engineering")

    para(doc,
         "Four sources with different native resolutions, aspect ratios, file formats and channel modes "
         "are unified behind one manifest schema. Beneath that sit content-hash deduplication, a "
         "collision-safe two-pass rename, lossless-where-possible grayscale generation with EXIF "
         "orientation handling, an automated verification pass, and a seeded stratified split. None of "
         "this is glamorous and all of it is load-bearing.")

    h3(doc, "13.3.5", "Systems Engineering Under a Hard Constraint")

    para(doc,
         "Fitting five stacked models into 6 GB required fp16 with fp32 master weights, gradient "
         "checkpointing, xFormers attention, gradient accumulation, and attention and VAE slicing at "
         "inference. Each is a deliberate trade-off with an explainable cost, documented in Table 9.1, "
         "rather than a framework default switched on hopefully.")

    h3(doc, "13.3.6", "Productionisation")

    para(doc,
         "The system is served rather than demonstrated: a FastAPI backend with asynchronous loading and "
         "health gating so that the server is never dishonest about its readiness, best-of-N seed "
         "selection by sharpness metric, per-request metadata headers making any output reproducible, "
         "and a working web frontend. Most fine-tuning projects of this kind terminate at a notebook.")

    h2(doc, "13.4", "Why This Is Not Trivial")

    para(doc,
         "Several specific difficulties are worth naming, because they are invisible in a finished "
         "system and are exactly what distinguishes working integration from a tutorial transcription.")

    numbered(doc, [
        "Version interfaces across diffusers, transformers and peft must align exactly; the adapter "
        "format, the gradient-checkpointing entry point and the pipeline constructor signature all "
        "changed across the versions in play.",
        "Latent-space and pixel-space normalisation must be split correctly — [0, 1] for conditioning, "
        "[-1, 1] for the VAE target. Interchanging them raises no error and degrades quality invisibly.",
        "The freeze and train boundary must be set correctly across five components, including reaching "
        "through the PEFT wrapper to enable checkpointing on the underlying model.",
        "The adapter must be held in fp32 during training while the surrounding computation runs in "
        "fp16, and cast temporarily for validation before being restored.",
        "Most importantly: a healthy-looking loss curve gave no indication that the adapter was broken. "
        "Only pipeline-level, generation-level evaluation exposed it. Building that evaluation "
        "discipline before it was needed is what made the diagnosis possible at all.",
    ])

    h2(doc, "13.5", "The Analogy, and Its Limits")

    para(doc,
         "The defensible framing is this. Nobody expects an application engineer to write a filesystem "
         "or a database engine from scratch before being taken seriously as a systems engineer. The "
         "value lies in correct system design, integration and reliability engineering around powerful "
         "existing components. The overwhelming majority of applied machine-learning work in industry is "
         "transfer learning and fine-tuning, because replicating a foundation-scale visual prior requires "
         "data and compute available at only a handful of organisations worldwide.")

    para(doc,
         "The limit of that analogy should also be acknowledged. An engineer building on a database has "
         "well-documented interfaces and predictable failure modes. Much of the difficulty here came "
         "precisely from the absence of those things — no recipe for the conditioning modality, no error "
         "raised by the normalisation hazard, no signal from the loss curve when the adapter broke. That "
         "is a fair characterisation of the work's difficulty, and it does not require inflating what "
         "was actually built.")

    h2(doc, "13.6", "Skills Demonstrated")

    table(doc, 13, "Competencies evidenced by specific artefacts in this project.",
          ["Competency", "Evidence"],
          [
              ["Applied deep learning", "Diffusion models, conditioning mechanisms, parameter-efficient fine-tuning"],
              ["ML systems engineering", "Memory budgeting, mixed precision, checkpoint/resume design, reproducibility"],
              ["Data engineering", "Multi-source unification, dedup, verification, seeded stratified splits"],
              ["Experimental method", "Controlled ablation, hypothesis elimination, falsifiable hypotheses on record"],
              ["Root-cause debugging", "Diagnosis of a non-deterministic system with no exception and no error signal"],
              ["Full-stack integration", "Inference server, REST API, web frontend, deployment configuration"],
              ["Technical judgement", "Knowing when to disable a component rather than trust it"],
          ],
          widths=[4.2, 11.2], font_size=8.8)

    h2(doc, "13.7", "Chapter Summary")

    para(doc,
         "The pretrained components are not original and are not claimed to be. The contribution is the "
         "adaptation of ControlNet to an unsupported conditioning modality, the training and data "
         "infrastructure built around the project's specific constraints, the controlled diagnosis of a "
         "genuine model failure, the memory engineering required to fit within 6 GB, and the deployment "
         "of the result as a served system.")


# =============================================================================
# CHAPTER 14
# =============================================================================

def chapter_14(doc):
    h1(doc, "14", "Comparative Analysis of Alternative Approaches")

    para(doc,
         "This chapter asks what would have been done had Stable Diffusion, ControlNet and LoRA not "
         "existed, and evaluates each alternative against this project's actual constraints. The "
         "exercise matters because it establishes that the architecture selected was chosen on reasoned "
         "grounds rather than adopted because it was fashionable.")

    h2(doc, "14.1", "Evaluation Axes")

    para(doc,
         "Six axes are used, weighted according to how binding each constraint actually proved to be. "
         "The weights are stated explicitly so that the ranking can be disputed on its merits.")

    table(doc, 14, "Evaluation axes and their weighting.",
          ["Axis", "Weight", "Why weighted this way"],
          [
              ["Output quality", "0.30", "The primary objective; a fast, cheap, poor result is worthless"],
              ["Compute efficiency", "0.20", "A hard 6 GB ceiling, not a preference"],
              ["Data efficiency", "0.20", "Under 1,000 paired images available in total"],
              ["Training stability", "0.15", "A single developer cannot supervise unstable training indefinitely"],
              ["Implementation simplicity", "0.10", "Matters, but is subordinate to feasibility"],
              ["Tolerance to misalignment", "0.05", "Low for grayscale (aligned by construction); rises for thermal"],
          ],
          widths=[3.8, 1.8, 9.8], font_size=8.8)

    h2(doc, "14.2", "The Alternatives")

    table(doc, 14, "Candidate approaches assessed against this project's constraints.",
          ["Approach", "Application here", "Advantages", "Disadvantages"],
          [
              ["Direct CNN regression",
               "Encoder–decoder predicting RGB per pixel",
               "Fast, cheap, stable, trivially debuggable",
               "**Regression to the mean: desaturated, blurry; structurally mismatched to a one-to-many problem**"],
              ["Autoencoder",
               "Compact latent representation (this is what SD's VAE already is)",
               "Efficient representation learning; a good building block",
               "No generative mechanism alone; MSE reconstruction is blurry; needs conditioning and perceptual loss bolted on"],
              ["U-Net (standalone)",
               "Direct grayscale-in, RGB-out translation",
               "Skip connections preserve fine detail; strong image-to-image backbone",
               "**No pretrained prior — every colour and texture prior must be learned from under 1,000 images**"],
              ["Pix2Pix (cGAN)",
               "Purpose-built for paired translation; proven on colourisation and thermal-to-RGB",
               "Adversarial loss forces sharp texture; strong published track record",
               "**Requires exact alignment (clashes with thermal parallax); unstable training; no pretrained transfer**"],
              ["CycleGAN",
               "Unpaired thermal and RGB sets linked by cycle consistency",
               "No pixel-aligned pairs required — forgiving of parallax",
               "**Weak structural guarantees; documented to hallucinate content; unstable; no pretrained prior**"],
              ["Diffusion from scratch",
               "Own denoising U-Net and noise schedule, no pretrained weights",
               "Natively multi-modal; state-of-the-art quality when it works",
               "**Replicating a LAION-scale prior on hundreds of images and one 6 GB GPU is not feasible**"],
              ["Transformer / DiT",
               "The direction the field is moving; later SD generations replace the U-Net",
               "Scales excellently with data and compute; state-of-the-art ceiling",
               "**Even more data- and compute-hungry; conditioning tooling far less mature**"],
              ["**SD + ControlNet + LoRA**",
               "**The approach adopted**",
               "**Generative multi-modality, strong pretrained prior, single-GPU feasibility, mature tooling**",
               "**Pretrained components are not original; inherits SD's biases; 36 s per image is not real-time**"],
          ],
          widths=[2.8, 4.0, 4.2, 4.4], font_size=7.8)

    h2(doc, "14.3", "Scoring")

    figure(doc, "fig_14_1_radar", 14,
           "Profile comparison across the six evaluation axes, and the resulting weighted aggregate "
           "ranking.", width_cm=15.4)

    para(doc,
         "The radar profile makes the selected approach's distinguishing property visible: it is the "
         "only candidate that is simultaneously strong on output quality, compute efficiency and data "
         "efficiency. The classical baselines are efficient but produce poor output. The from-scratch "
         "generative approaches would produce excellent output but are infeasible at this scale. Only "
         "the pretrained-and-adapted approach occupies both regions at once, and it does so precisely "
         "because pretraining moves the data requirement off this project's budget.")

    figure(doc, "fig_14_2_tradeoff", 14,
           "Approximate paired-data requirement against achievable output quality. The shaded band marks "
           "the data actually available.", width_cm=14.6)

    h2(doc, "14.4", "The Throughline")

    para(doc,
         "Every from-scratch alternative fails on at least one of three counts. It lacks a mechanism for "
         "the one-to-many ambiguity, and so produces desaturated averages. It lacks a pretrained visual "
         "prior, and so requires one to two orders of magnitude more data than is available. Or it is "
         "unstable to train, and so requires supervision effort that a single developer on a "
         "time-bounded project cannot supply.")

    para(doc,
         "Pretrained diffusion with ControlNet and LoRA is the only option in the survey that "
         "simultaneously delivers generative diversity, strong pretrained priors and single-consumer-GPU "
         "feasibility. Using a pretrained backbone here is not a shortcut around the engineering; it is "
         "the only approach that is feasible at this scale, and making it work correctly is where the "
         "engineering actually was.")

    h2(doc, "14.5", "Chapter Summary")

    para(doc,
         "Eight approaches were assessed against six weighted axes reflecting this project's real "
         "constraints. The adopted architecture ranks first, driven by the combination of pretrained "
         "priors and generative multi-modality that no other candidate offers within the available "
         "compute and data budget. The comparison is a decision record rather than a general claim about "
         "these architectures.")


# =============================================================================
# CHAPTER 15
# =============================================================================

def chapter_15(doc):
    h1(doc, "15", "Challenges and Engineering Problems")

    para(doc,
         "This chapter documents every significant problem encountered, in each case stating the "
         "problem, its cause, the solution applied and what was learned. Unresolved items are listed "
         "alongside resolved ones.")

    figure(doc, "fig_15_1_challenge_matrix", 15,
           "Challenge register plotted by severity against resolution status. Shaded bands mark items "
           "that are either critical or not yet resolved.", width_cm=14.8)

    h2(doc, "15.1", "VRAM Exhaustion on a 6 GB GPU")

    para(doc,
         "Problem. Stable Diffusion with ControlNet requires roughly 7 GB in a default configuration "
         "against 6 GB available, causing either an immediate out-of-memory failure or silent paging to "
         "system memory that turns a 36-second generation into several minutes.")

    para(doc,
         "Cause. Five models must be resident simultaneously — U-Net at approximately 3.4 GB in fp32, "
         "ControlNet at 1.4 GB, the text encoder at 0.5 GB, the VAE at 0.2 GB — plus roughly 1 GB of "
         "activations and 0.5 GB of CUDA context overhead.")

    para(doc,
         "Solution. The stack of six optimisations set out in Table 9.1, reducing peak usage to "
         "approximately 3.6 GB. Despite this, sustained training still failed on local hardware, as "
         "documented in Section 6.1, which forced the migration to a hosted runtime.")

    para(doc,
         "Lesson. Memory optimisation has a floor. The techniques applied here are sufficient for "
         "inference and short runs but not for multi-thousand-step training with ControlNet active. "
         "Recognising that boundary and migrating, rather than continuing to shave megabytes, was the "
         "correct call.")

    h2(doc, "15.2", "A Trained Adapter That Degraded Output")

    para(doc,
         "Problem. A completed training run produced a LoRA adapter that made generation measurably "
         "worse, introducing blocky, oversaturated artifacts.")

    para(doc,
         "Cause. Not fully determined. The fault was localised to the adapter by the three-way ablation "
         "in Chapter 10, and six alternative explanations were eliminated by test. Two hypotheses remain "
         "open: a tenfold learning-rate imbalance between the adapter and ControlNet, and a suspected "
         "interaction between PEFT and reentrant gradient checkpointing.")

    para(doc,
         "Solution. The adapter is disabled in production. The trained ControlNet, which the ablation "
         "showed to be sound, is retained and served. Independent checkpointing is what made that "
         "separation possible.")

    para(doc,
         "Lesson. The most valuable lesson in the project. A training run that completes without error "
         "and produces numerically clean weights has not thereby produced good weights. Verification "
         "must happen at the level of generated output, not at the level of the loss curve.")

    h2(doc, "15.3", "The Physics Ceiling")

    para(doc,
         "Problem. Thermal-to-RGB translation cannot achieve accurate object colour.")

    para(doc,
         "Cause. Colour information is absent from the thermal signal, as established in Chapter 1. This "
         "is a property of the sensing physics.")

    para(doc,
         "Mitigation. Not a defect to be fixed, but a constraint to be worked within. Expectations are "
         "set explicitly in Table 10.1, evaluation is framed around structural fidelity and plausibility "
         "rather than colour accuracy, and Step 4 of the roadmap proposes two-channel conditioning as a "
         "genuine partial mitigation — supplying a physical anchor for colour decisions rather than "
         "accepting the ambiguity as fixed.")

    para(doc,
         "Lesson. Distinguishing a physical limit from an engineering defect is a prerequisite for "
         "productive debugging. Conflating them means work is directed at a problem that cannot be "
         "solved, while the problem that can be is left untouched.")

    h2(doc, "15.4", "Non-Standard ControlNet Conditioning")

    para(doc,
         "Problem. ControlNet is designed for canny, depth, pose and segmentation conditioning. This "
         "project conditions on raw intensity, for which no published recipe exists.")

    para(doc,
         "Cause. Thermal intensity encodes temperature, not geometry. Temperature boundaries do not "
         "reliably coincide with visual object boundaries, and the warmest regions can be misread as "
         "foreground edges when they are merely warm surfaces.")

    para(doc,
         "Solution and status. Validated empirically for grayscale, where the measured structural "
         "fidelity of 0.942 in Chapter 11 confirms the adaptation works. Partially mitigated for "
         "thermal, where structural distortion was observed. Candidate improvements include applying a "
         "Sobel gradient to emphasise boundaries, or the two-channel conditioning of Step 4.")

    para(doc,
         "Lesson. A mechanism can generalise beyond its documented use cases if the reason it works is "
         "understood rather than merely its interface. But such a generalisation must be validated, "
         "never assumed.")

    h2(doc, "15.5", "Windows DataLoader Multiprocessing")

    para(doc,
         "Problem. PyTorch's DataLoader raised a bootstrapping RuntimeError when workers were enabled.")

    para(doc,
         "Cause. Windows multiprocessing uses spawn rather than fork semantics. Each child re-imports "
         "the main module, which fails without a properly guarded entry point.")

    para(doc,
         "Solution. Workers set to zero on Windows, moving all data loading onto the main thread. Two "
         "workers are used on Colab's Linux runtime.")

    para(doc,
         "Lesson. Reliable and slow beats fast and broken. The cost is real — the GPU waits on the CPU, "
         "reducing utilisation — but a training run that completes is worth more than one that is "
         "faster in principle and crashes in practice.")

    h2(doc, "15.6", "Git LFS Pointer Stubs")

    para(doc,
         "Problem. The local Stable Diffusion directory contained configuration files and no model "
         "weights, causing confusing failures far from the actual cause.")

    para(doc,
         "Cause. The repository was cloned without Git LFS installed. LFS-tracked files are replaced by "
         "small text pointers that carry the correct names and extensions but no model data.")

    para(doc,
         "Solution. The loader validates weights explicitly rather than inferring their presence.")

    code_block(doc,
               'def _has_weights(folder: Path) -> bool:\n'
               '    """True only if the folder holds actual weight files."""\n'
               '    if not folder.exists():\n'
               '        return False\n'
               '    return bool(list(folder.glob("*.safetensors")) +\n'
               '                list(folder.glob("*.bin")) +\n'
               '                list(folder.glob("*.ckpt")))\n\n'
               '# model_index.json alone is not evidence that weights exist')

    para(doc,
         "Lesson. Validate the resource you actually depend on, not a proxy for it. The presence of a "
         "configuration file says nothing about the presence of weights, and the difference between the "
         "two produces an error message that points nowhere useful.")

    h2(doc, "15.7", "A Broken SSL Certificate Path")

    para(doc,
         "Problem. Every HTTPS request to HuggingFace failed with a FileNotFoundError before any network "
         "connection was attempted.")

    para(doc,
         "Cause. The system SSL_CERT_FILE environment variable pointed into the virtual environment of "
         "an unrelated, deleted project. Python's SSL layer attempted to load a certificate bundle that "
         "no longer existed.")

    para(doc,
         "Solution. A startup check clears invalid SSL environment variables before any network call is "
         "made.")

    para(doc,
         "Lesson. Environment state persists beyond the project that created it. An error deep inside a "
         "networking library may have nothing to do with networking.")

    h2(doc, "15.8", "The Decompression-Bomb Guard")

    para(doc,
         "Problem. Dataset preparation crashed partway through the HD batch. Cause: a source image "
         "exceeding roughly 200 megapixels tripped Pillow's DecompressionBombError guard. Solution: "
         "MAX_IMAGE_PIXELS raised explicitly at import, matching the existing precedent in "
         "prepare_paired_dataset.py. This is covered fully in Section 12.3.")

    para(doc,
         "Lesson. When a security guard fires on trusted input, the correct response is to understand "
         "the threat model it defends against, confirm it does not apply, and then raise the limit "
         "deliberately and consistently — rather than catching the exception and moving on.")

    h2(doc, "15.9", "Multi-Source Dataset Unification")

    para(doc,
         "Problem. Four sources with different resolutions, aspect ratios, formats and channel modes had "
         "to feed one trainer.")

    para(doc,
         "Solution. One manifest schema, per-class preparation scripts, identical spatial transforms "
         "within each pair, explicit channel-mode handling, and portable relative paths.")

    para(doc,
         "Lesson. Investing in a stable data interface early pays for itself. Adding the HD class "
         "required a new preparation script and no change whatsoever to the trainer.")

    h2(doc, "15.10", "Open Item: Missing Quantitative Metrics")

    para(doc,
         "Problem. SSIM, PSNR and FID are not computed during training. Quality assessment rests on "
         "visual inspection of validation grids.")

    para(doc,
         "Consequence. There is no objective basis for comparing two training runs, detecting the onset "
         "of overfitting, or quantifying whether a change helped. The over-saturation measured in "
         "Chapter 11 was found during report preparation rather than during training, which is precisely "
         "the kind of finding a metric suite exists to surface earlier.")

    para(doc, "Status. Open. Scheduled as Step 5 of the roadmap in Chapter 16.")

    h2(doc, "15.11", "Open Item: VAE Tiling Absent in the Production Loader")

    para(doc,
         "Problem. VAE tiling and slicing are enabled in the standalone inference CLI but not in the "
         "production loader, leaving the served endpoint exposed to out-of-memory failure during the "
         "final decode step.")

    para(doc, "Status. Open, with a known two-line fix.")

    code_block(doc,
               '# backend/pipeline/loader.py, after pipeline.to(device)\n'
               'pipeline.enable_vae_tiling()\n'
               'pipeline.enable_vae_slicing()')

    para(doc,
         "Lesson. A fix applied in one execution path is not a fix. Corrections discovered during "
         "debugging need to be propagated deliberately back into the production path, or they create a "
         "divergence in which the debugging tool is more robust than the deployed service.")

    h2(doc, "15.12", "Open Item: Train and Inference Prompt Drift")

    para(doc,
         "Problem. The prompt used at inference is not guaranteed to match the caption used during "
         "training. Because the model learned to associate a particular caption distribution with a "
         "particular output distribution, drift between them shifts output in ways that are difficult to "
         "attribute.")

    para(doc, "Status. Partially mitigated by deriving captions programmatically. Full enforcement is open.")

    h2(doc, "15.13", "Chapter Summary")

    table(doc, 15, "Consolidated challenge register.",
          ["Challenge", "Category", "Severity", "Status"],
          [
              ["VRAM exhaustion", "Computational", "Critical", "Resolved (with migration)"],
              ["Harmful LoRA adapter", "Methodological", "Critical", "**Mitigated; root cause open**"],
              ["Physics ceiling", "Physical", "Critical", "Inherent; partial mitigation planned"],
              ["Non-standard conditioning", "Architectural", "High", "Validated for grayscale"],
              ["SSL certificate path", "Environmental", "High", "Resolved"],
              ["Git LFS pointer stubs", "Environmental", "Moderate", "Resolved"],
              ["Windows DataLoader", "Platform", "Moderate", "Worked around"],
              ["Decompression-bomb guard", "Data", "Moderate", "Resolved"],
              ["Multi-source unification", "Data", "Moderate", "Resolved"],
              ["Missing SSIM / PSNR / FID", "Methodological", "High", "**Open**"],
              ["VAE tiling in production", "Deployment", "High", "**Open**"],
              ["Prompt drift", "Training", "Moderate", "Partially mitigated"],
          ],
          widths=[4.6, 3.4, 2.6, 4.8], font_size=8.6)


# =============================================================================
# CHAPTER 16
# =============================================================================

def chapter_16(doc):
    h1(doc, "16", "Scaling Roadmap")

    para(doc,
         "This chapter sets out the route from the current grayscale prototype back to the thermal "
         "problem the project originally set out to solve. Two steps are complete or in progress; four "
         "remain.")

    figure(doc, "fig_16_1_roadmap", 16,
           "Six-step roadmap from grayscale prototype to thermal solution, with current status.",
           width_cm=15.0)

    h2(doc, "16.1", "Step 1 — Prove the Pipeline Mechanics")

    para(doc,
         "Status: complete. Validate the dataset schema, training loop, checkpoint hygiene and adapter "
         "sizing on grayscale, where physical ambiguity is minimal and data is effectively free. "
         "Chapter 11 reports the evidence: structural fidelity of 0.942 on held-out samples, a sustained "
         "downward loss trend, and a working end-to-end path from preparation through to a served API.")

    h2(doc, "16.2", "Step 2 — Push Fidelity with Higher-Quality Data")

    para(doc,
         "Status: in progress. Train the same unchanged pipeline on the 144-pair HD dataset. The purpose "
         "is specifically to demonstrate that output quality scales with data quality without requiring "
         "code changes — which is the claim the manifest abstraction has been making since Chapter 3.")

    h2(doc, "16.3", "Step 3 — Reintroduce Thermal Data")

    para(doc,
         "Revisit the original 4,146-pair thermal set, or adopt a public thermal-visible benchmark for "
         "greater condition diversity, using the now-hardened pipeline and a corrected adapter recipe. "
         "Only the class configuration and captions change; the manifest schema and the trainer are "
         "unchanged. The training script's own header comment records this as a design intent from the "
         "outset.")

    para(doc,
         "Before this step, the two open hypotheses from Chapter 10 should be tested, since retraining "
         "an adapter on the harder thermal problem without first resolving why the previous one failed "
         "would reintroduce a known unknown.")

    h2(doc, "16.4", "Step 4 — Two-Channel ControlNet")

    para(doc,
         "This is the step that attacks the physics ceiling rather than accepting it, and it is the most "
         "technically interesting item on the roadmap.")

    figure(doc, "fig_16_2_two_channel", 16,
           "The proposed two-channel conditioning upgrade: structure from the visible band, semantics "
           "from the thermal band.", width_cm=15.0)

    para(doc,
         "The proposal is to condition on both a visible or near-infrared grayscale image and a "
         "registered thermal image simultaneously. The rationale follows directly from the failure modes "
         "of each modality alone. Given only thermal, the model invents texture, because thermal lacks "
         "the high-frequency detail that defines visual appearance. Given only grayscale, the model "
         "invents colour from generic contextual priors. Given both, it is constrained on both axes at "
         "once: it knows precisely where the edges are from the grayscale channel, and it knows "
         "something about what kind of object is present from the thermal channel — a warm body against "
         "a cool wall is unambiguous in thermal even when the two are identical in grayscale.")

    para(doc,
         "This directly attacks the one-to-many ambiguity of Section 1.3.1 by supplying a physical "
         "anchor for colour decisions. It does not eliminate the ambiguity — a red and a blue car at the "
         "same temperature remain indistinguishable — but it substantially narrows it for the large "
         "class of cases where thermal signature correlates with object category.")

    para(doc,
         "The dominant risk is registration. Two physically separate lenses produce parallax that is "
         "difficult to eliminate for close or dynamic scenes, and this is the acknowledged bottleneck in "
         "the cross-spectral literature surveyed in Section 2.11.")

    h2(doc, "16.5", "Step 5 — Close the Rigour Gaps")

    para(doc, "The open items from Chapter 15, addressed as a group.")

    numbered(doc, [
        "Implement SSIM, PSNR and FID within the training loop, so that runs can be compared "
        "objectively and regressions such as the measured over-saturation are caught during training.",
        "Merge the adapter at serve time rather than applying it at runtime, eliminating per-step "
        "overhead and fp16 imprecision — contingent on a retrained adapter being validated first.",
        "Enable VAE tiling and slicing in the production loader.",
        "Enforce exact prompt consistency between training and inference.",
    ])

    h2(doc, "16.6", "Step 6 — Real Dual-Sensor Capture")

    para(doc,
         "Address the registration problem that Step 4 depends on, by one of two routes. A calibrated "
         "dual-sensor rig with an explicit registration stage using cross-spectral feature matching or "
         "mutual-information alignment. Or synthetic thermal generation from RGB and depth, producing "
         "perfectly aligned training pairs at scale without new hardware — trading physical realism for "
         "alignment guarantees and volume, which for the purpose of training a structural conditioner "
         "may well be the better bargain.")

    h2(doc, "16.7", "End State")

    para(doc,
         "A thermal image conditions a two-channel ControlNet, optionally alongside visible structure. "
         "The resulting residuals drive a Stable Diffusion U-Net carrying a properly sized and properly "
         "validated adapter. The output is a photorealistic RGB rendering, served through the FastAPI "
         "and frontend stack that already exists today — which is to say the deployment work is already "
         "done, and what remains is model work.")


# =============================================================================
# CHAPTER 17
# =============================================================================

def chapter_17(doc):
    h1(doc, "17", "Future Scope")

    para(doc,
         "Beyond the roadmap, which is specifically the route back to thermal, four broader workstreams "
         "are identified.")

    figure(doc, "fig_17_1_future_scope", 17,
           "Future work grouped into model, data, evaluation and deployment workstreams.",
           width_cm=15.2)

    h2(doc, "17.1", "Model Architecture")

    para(doc,
         "Migrating to SDXL would provide native 1024×1024 generation and a stronger visual prior, at "
         "roughly triple the parameter count — feasible on hosted hardware but not on the original 6 GB "
         "target, which makes it a deliberate trade of accessibility for quality. Transformer-based "
         "backbones such as DiT variants and Flux represent the direction the field is moving and offer "
         "a higher quality ceiling, though their conditioning tooling remains less mature than "
         "ControlNet's. Nearer term, retraining the adapter under the corrected recipe implied by the "
         "two open hypotheses is the single highest-value model change available.")

    h2(doc, "17.2", "Data")

    para(doc,
         "Scaling the HD dataset from 144 pairs to several thousand is the most straightforward "
         "improvement available, given that the pairing pipeline is automated and verified. Adopting a "
         "public thermal-visible benchmark would supply condition diversity that self-collected data "
         "cannot easily match. Replacing the HSV caption heuristic with a learned captioning model would "
         "provide captions describing scene content rather than global colour statistics, giving the "
         "text encoder considerably more to condition on. Synthetic thermal generation from RGB and "
         "depth would address the alignment problem at scale.")

    h2(doc, "17.3", "Evaluation")

    para(doc,
         "Beyond the metric suite scheduled in the roadmap, a held-out perceptual study with human "
         "raters would measure what the metrics only approximate. Per-class quality breakdown would "
         "reveal whether the model performs uniformly across Cars, Flowers and Desert or is carried by "
         "the dominant class. A regression suite running a fixed input set across every saved checkpoint "
         "would make quality changes visible as they occur rather than in retrospect.")

    h2(doc, "17.4", "Deployment")

    para(doc,
         "Merging the adapter and enabling VAE tiling are immediate items. Beyond them, ONNX or "
         "TensorRT export would materially reduce the 36-second inference time, which is the principal "
         "obstacle to any interactive or video application. Edge deployment on Jetson-class hardware "
         "would matter for the UAV and autonomous-vehicle applications of Section 1.6, where "
         "transmitting imagery to a server is often not viable. A mobile client and a batch video "
         "pipeline would extend the system from single-image demonstration to operational use.")

    h2(doc, "17.5", "Chapter Summary")

    para(doc,
         "The highest-value near-term work is resolving the adapter root cause and implementing "
         "quantitative metrics, since both directly address the limitations this report has documented. "
         "Beyond that, data scale is the most reliable lever on quality, and inference latency is the "
         "principal obstacle to operational deployment.")


# =============================================================================
# CHAPTER 18
# =============================================================================

def chapter_18(doc):
    h1(doc, "18", "Conclusion")

    h2(doc, "18.1", "Summary of Work")

    para(doc,
         "This project set out to translate single-channel intensity imagery into plausible "
         "photorealistic RGB, and built a complete system to do so: a verified multi-source dataset "
         "pipeline, a custom training loop composing a frozen Stable Diffusion v1.5 backbone with a "
         "trainable ControlNet and LoRA adapter, an inference path, and a served API with a web "
         "frontend — all within a 6 GB consumer GPU budget for inference, and on a hosted runtime for "
         "sustained training.")

    para(doc,
         "Four dataset classes totalling 945 verified pairs were prepared and unified behind a single "
         "manifest schema. Four training runs were executed and instrumented. The deployed model "
         "preserves structure with a mean luminance correlation of 0.942 against its conditioning input "
         "on held-out validation samples, while over-saturating colour by a factor of 2.0 to 4.7. "
         "Inference completes in approximately 36 seconds per 512×512 image.")

    h2(doc, "18.2", "Principal Findings")

    numbered(doc, [
        "ControlNet transfers successfully to raw intensity conditioning, a modality it was not designed "
        "for and for which no published recipe exists. The measured structural fidelity establishes "
        "this for grayscale; the thermal case is harder and remains partially validated.",
        "Thermal-to-RGB translation has a physics-level ceiling. True object colour is absent from the "
        "input rather than difficult to extract, which no amount of data, capacity or compute can "
        "remedy. Distinguishing this constraint from engineering defects was the central intellectual "
        "task of the project.",
        "A completed training run producing numerically clean weights does not thereby produce good "
        "weights. A trained adapter degraded output while its loss curve looked entirely healthy, and "
        "only generation-level evaluation exposed it.",
        "Controlled ablation is a practical tool for black-box model debugging. A three-way ablation "
        "localised the fault definitively where a retrain-and-hope cycle would have obscured it.",
        "Independent checkpointing of sub-models is a high-value design decision. It is the sole reason "
        "a sound ControlNet could be retained when its companion adapter had to be discarded.",
    ])

    h2(doc, "18.3", "On the Question of Originality")

    para(doc,
         "The report has been explicit throughout, and the position bears restating in closing. Stable "
         "Diffusion, ControlNet and LoRA are not this project's inventions. What this project "
         "contributed is the adaptation of ControlNet to an unsupported conditioning modality with a "
         "reasoned basis and empirical validation; a training pipeline built around specific constraints "
         "rather than copied from an example script; multi-source data engineering with verification "
         "throughout; the controlled diagnosis of a genuine model failure with alternative explanations "
         "eliminated by test and open hypotheses left on record; memory engineering to fit five models "
         "into 6 GB; and productionisation as a served system rather than a notebook.")

    para(doc,
         "That is a claim about integration, adaptation and diagnosis rather than about architecture, "
         "and it is made deliberately in those terms. It is also, as Chapter 13 argues, an accurate "
         "description of the great majority of applied machine-learning work — because replicating a "
         "foundation-scale visual prior is available to almost no one, while adapting one correctly is "
         "the skill that actually determines whether a system works.")

    h2(doc, "18.4", "Limitations")

    para(doc,
         "Three limitations are material and are stated plainly rather than buried. Quantitative "
         "perceptual metrics were not implemented, so quality assessment rested on visual inspection and "
         "the over-saturation defect was found late. The LoRA adapter's root cause remains undetermined, "
         "with two hypotheses on record but neither yet tested. And the thermal case — the problem the "
         "project originally set out to solve — remains partially addressed; the pipeline is validated "
         "for grayscale and the route back to thermal is designed, but not yet travelled.")

    h2(doc, "18.5", "Closing Remarks")

    para(doc,
         "The most useful outcome of this project was not the working system. It was learning to "
         "distinguish between three categories of problem that present identically from the outside: "
         "problems that are physically impossible, problems that are engineering defects, and problems "
         "that are instrumentation failures preventing the first two from being told apart. The decision "
         "to move from thermal to grayscale was not a retreat to an easier problem — it was the "
         "recognition that two unknowns were confounded and that no amount of further effort against "
         "thermal data would separate them.")

    para(doc,
         "That judgement, and the controlled experiment that followed from it, are the parts of this "
         "work most likely to transfer to whatever problem comes next.")


# =============================================================================
# CHAPTER 19
# =============================================================================

REFERENCES = [
    "J. Ho, A. Jain, and P. Abbeel, “Denoising Diffusion Probabilistic Models,” in Advances in Neural "
    "Information Processing Systems (NeurIPS), vol. 33, pp. 6840–6851, 2020.",

    "R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, “High-Resolution Image Synthesis with "
    "Latent Diffusion Models,” in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern "
    "Recognition (CVPR), pp. 10684–10695, 2022.",

    "L. Zhang, A. Rao, and M. Agrawala, “Adding Conditional Control to Text-to-Image Diffusion Models,” "
    "in Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pp. 3836–3847, "
    "2023.",

    "E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen, “LoRA: Low-Rank "
    "Adaptation of Large Language Models,” in International Conference on Learning Representations "
    "(ICLR), 2022.",

    "S. Mangrulkar, S. Gugger, L. Debut, Y. Belkada, S. Paul, and B. Bossan, “PEFT: State-of-the-Art "
    "Parameter-Efficient Fine-Tuning Methods,” GitHub repository, HuggingFace, 2022. [Online]. "
    "Available: https://github.com/huggingface/peft",

    "P. Isola, J.-Y. Zhu, T. Zhou, and A. A. Efros, “Image-to-Image Translation with Conditional "
    "Adversarial Networks,” in Proceedings of the IEEE Conference on Computer Vision and Pattern "
    "Recognition (CVPR), pp. 1125–1134, 2017.",

    "J.-Y. Zhu, T. Park, P. Isola, and A. A. Efros, “Unpaired Image-to-Image Translation using "
    "Cycle-Consistent Adversarial Networks,” in Proceedings of the IEEE International Conference on "
    "Computer Vision (ICCV), pp. 2223–2232, 2017.",

    "I. J. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville, and "
    "Y. Bengio, “Generative Adversarial Networks,” in Advances in Neural Information Processing Systems "
    "(NeurIPS), vol. 27, 2014.",

    "O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional Networks for Biomedical Image "
    "Segmentation,” in Medical Image Computing and Computer-Assisted Intervention (MICCAI), Lecture "
    "Notes in Computer Science, vol. 9351, pp. 234–241, 2015.",

    "A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell, P. Mishkin, "
    "J. Clark, G. Krueger, and I. Sutskever, “Learning Transferable Visual Models from Natural Language "
    "Supervision,” in Proceedings of the 38th International Conference on Machine Learning (ICML), "
    "pp. 8748–8763, 2021.",

    "D. P. Kingma and M. Welling, “Auto-Encoding Variational Bayes,” in International Conference on "
    "Learning Representations (ICLR), 2014.",

    "J. Song, C. Meng, and S. Ermon, “Denoising Diffusion Implicit Models,” in International Conference "
    "on Learning Representations (ICLR), 2021.",

    "W. Zhao, L. Bai, Y. Rao, J. Zhou, and J. Lu, “UniPC: A Unified Predictor-Corrector Framework for "
    "Fast Sampling of Diffusion Models,” in Advances in Neural Information Processing Systems (NeurIPS), "
    "vol. 36, 2023.",

    "T. Hang, S. Gu, C. Li, J. Bao, D. Chen, H. Hu, X. Geng, and B. Guo, “Efficient Diffusion Training "
    "via Min-SNR Weighting Strategy,” in Proceedings of the IEEE/CVF International Conference on "
    "Computer Vision (ICCV), pp. 7441–7451, 2023.",

    "R. Zhang, P. Isola, and A. A. Efros, “Colorful Image Colorization,” in Proceedings of the European "
    "Conference on Computer Vision (ECCV), Lecture Notes in Computer Science, vol. 9907, pp. 649–666, "
    "2016.",

    "R. Zhang, J.-Y. Zhu, P. Isola, X. Geng, A. S. Lin, T. Yu, and A. A. Efros, “Real-Time "
    "User-Guided Image Colorization with Learned Deep Priors,” ACM Transactions on Graphics, vol. 36, "
    "no. 4, pp. 1–11, 2017.",

    "C. Kuang, X. Zhu, J. Ma, and J. Jiang, “Thermal Infrared Colorization via Conditional Generative "
    "Adversarial Network,” Infrared Physics & Technology, vol. 107, art. 103338, 2020.",

    "A. Berg, J. Ahlberg, and M. Felsberg, “Generating Visible Spectrum Images from Thermal Infrared,” "
    "in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops "
    "(CVPRW), pp. 1143–1152, 2018.",

    "H. Zhang, V. A. Sindagi, and V. M. Patel, “Thermal-to-Visible Face Synthesis and Recognition using "
    "Multi-Stream Generative Adversarial Networks,” in IEEE International Conference on Automatic Face "
    "and Gesture Recognition (FG), 2019.",

    "J. Ma, Y. Ma, and C. Li, “Infrared and Visible Image Fusion Methods and Applications: A Survey,” "
    "Information Fusion, vol. 45, pp. 153–178, 2019.",

    "Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, “Image Quality Assessment: From Error "
    "Visibility to Structural Similarity,” IEEE Transactions on Image Processing, vol. 13, no. 4, "
    "pp. 600–612, 2004.",

    "M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, and S. Hochreiter, “GANs Trained by a Two "
    "Time-Scale Update Rule Converge to a Local Nash Equilibrium,” in Advances in Neural Information "
    "Processing Systems (NeurIPS), vol. 30, 2017.",

    "I. Loshchilov and F. Hutter, “Decoupled Weight Decay Regularization,” in International Conference "
    "on Learning Representations (ICLR), 2019.",

    "P. Micikevicius, S. Narang, J. Alben, G. Diamos, E. Elsen, D. Garcia, B. Ginsburg, M. Houston, "
    "O. Kuchaiev, G. Venkatesh, and H. Wu, “Mixed Precision Training,” in International Conference on "
    "Learning Representations (ICLR), 2018.",

    "T. Chen, B. Xu, C. Zhang, and C. Guestrin, “Training Deep Nets with Sublinear Memory Cost,” "
    "arXiv preprint arXiv:1604.06174, 2016.",

    "B. Lefaudeux, F. Massa, D. Liskovich, W. Xiong, V. Caggiano, S. Naren, M. Xu, J. Hu, M. Tintore, "
    "S. Zhang, P. Labatut, and D. Haziza, “xFormers: A Modular and Hackable Transformer Modelling "
    "Library,” GitHub repository, Meta AI, 2022. [Online]. Available: "
    "https://github.com/facebookresearch/xformers",

    "J. Ho and T. Salimans, “Classifier-Free Diffusion Guidance,” in NeurIPS Workshop on Deep "
    "Generative Models and Downstream Applications, 2021.",

    "C. Schuhmann, R. Beaumont, R. Vencu, C. Gordon, R. Wightman, M. Cherti, T. Coombes, A. Katta, "
    "C. Mullis, M. Wortsman, P. Schramowski, S. Kundurthy, K. Crowson, L. Schmidt, R. Kaczmarczyk, and "
    "J. Jitsev, “LAION-5B: An Open Large-Scale Dataset for Training Next Generation Image-Text Models,” "
    "in Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track, "
    "vol. 35, 2022.",

    "P. von Platen, S. Patil, A. Lozhkov, P. Cuenca, N. Lambert, K. Rasul, M. Davaadorj, and T. Wolf, "
    "“Diffusers: State-of-the-Art Diffusion Models,” GitHub repository, HuggingFace, 2022. [Online]. "
    "Available: https://github.com/huggingface/diffusers",

    "A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, "
    "L. Antiga, A. Desmaison, A. Köpf, E. Yang, Z. DeVito, M. Raison, A. Tejani, S. Chilamkurthy, "
    "B. Steiner, L. Fang, J. Bai, and S. Chintala, “PyTorch: An Imperative Style, High-Performance Deep "
    "Learning Library,” in Advances in Neural Information Processing Systems (NeurIPS), vol. 32, 2019.",

    "S. Zagoruyko and N. Komodakis, “Wide Residual Networks,” in Proceedings of the British Machine "
    "Vision Conference (BMVC), 2016.",

    "W. Peebles and S. Xie, “Scalable Diffusion Models with Transformers,” in Proceedings of the "
    "IEEE/CVF International Conference on Computer Vision (ICCV), pp. 4195–4205, 2023.",

    "D. Podell, Z. English, K. Lacey, A. Blattmann, T. Dockhorn, J. Müller, J. Penna, and R. Rombach, "
    "“SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis,” in International "
    "Conference on Learning Representations (ICLR), 2024.",
]


def chapter_19(doc):
    h1(doc, "19", "References")

    para(doc,
         "References are formatted in IEEE style and are cited by bracketed number where referred to in "
         "the text.", italic=True, size=10)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)

    for i, ref in enumerate(REFERENCES, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(1.1)
        p.paragraph_format.first_line_indent = Cm(-1.1)
        p.paragraph_format.space_after = Pt(6)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run(f"[{i}]   ")
        r.bold = True
        r.font.size = Pt(10)
        r.font.color.rgb = BLACK
        r2 = p.add_run(ref)
        r2.font.size = Pt(10)
        r2.font.color.rgb = BLACK
