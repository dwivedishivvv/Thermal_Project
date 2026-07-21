# ThermoVision AI — Project Explanation & Presentation Script

**Purpose:** A complete, defensible explanation of this project for professors, interviewers, and researchers — covering the problem, the work done, the honest answer to "did you build something new," the scaling roadmap, first-principles alternatives, and a spoken script to deliver it confidently.

**Companion documents:** `01_Project_Progress_Report.md` (what was built), `02_Challenges_And_Problems_Report.md` (what went wrong and why), `grayscale_thermal_colorization_research.md` (the original research justification for the grayscale+thermal dual-conditioning idea). This document ties all three into one coherent narrative and adds material those reports don't cover.

---

## 1. The Project From the Beginning

### The problem

A thermal infrared camera measures **surface temperature**, not **surface color**. Its output is a heat map — useful for seeing in the dark, through smoke, or through camouflage, but visually alien: a person is a bright blob, a car is a warm silhouette, and none of it looks like the world a human eye or an ordinary camera sees. The project's problem statement is: **given a thermal image, generate a plausible, photorealistic RGB image of the same scene** — effectively teaching a model to "imagine" what a heat signature would look like in visible light.

### Why it matters

Thermal sensing is used precisely in the conditions where visible cameras fail: night operations, fog/smoke, search-and-rescue, perimeter security, autonomous-vehicle perception in poor visibility, and military/industrial inspection. In all of these, a human operator (or a downstream vision model trained on RGB data) benefits enormously from a translated, intuitive RGB view rather than a raw heat map. This is an active, real research area — cross-spectral image translation and thermal-to-visible synthesis are studied for exactly these applications (see the GAN-based thermal-to-visible literature cited in the research report).

### Why grayscale first, not thermal — the honest version

This project did **not** start with grayscale by default — it started with real thermal data. Here is the actual sequence, and it's a better story than "I picked the easy path":

**Phase 0 — the real attempt.** The project began with 4,146 paired thermal-IR/RGB images (`dataset/train/ir` and `dataset/train/vis`), and a full ControlNet + LoRA training run was completed on that data (`checkpoints/final_model`, rank-16 LoRA, documented in `01_Project_Progress_Report.md`). This is not a hypothetical — it's a finished run with saved checkpoints.

**The diagnosis.** The same day, `02_Challenges_And_Problems_Report.md` documents a rigorous post-mortem that surfaced two categories of problem:

- **A fundamental, physics-level ceiling.** Thermal and RGB cameras capture genuinely different information. Two objects at the same temperature but different visible colors are *indistinguishable* in a thermal image — a **one-to-many mapping problem** with no code fix. The report estimates a realistic accuracy ceiling around 70–90% photorealism, with true object color (0–20%) fundamentally unrecoverable from heat alone.
- **A stack of concrete engineering problems on top of that ceiling**, several of which actively obscured whether the pipeline itself was even correct: 6GB VRAM forcing aggressive memory tricks, a non-standard use of raw thermal intensity as ControlNet conditioning (ControlNet was designed for canny/depth/pose, not temperature gradients), and — most importantly — **the trained rank-16 LoRA adapter from that run was later verified to be actively harmful** (`backend/config.py`, dated 2026-07-17): a controlled ablation (ControlNet alone vs. ControlNet+LoRA vs. LoRA alone with `controlnet_scale=0`) showed the LoRA alone reproduced the same blocky, oversaturated artifacts — the damage was isolated to the adapter, not corrupted weights, not the merge precision, not the prompt. `USE_LORA` is still `False` in production today.

**The decision.** With a fundamental ceiling on one axis and an unproven, partially-broken pipeline on the other, continuing to debug against real thermal data conflated two unknowns at once: *is the science hard, or is my pipeline buggy?* The engineering call was to isolate the variable — **switch to grayscale→RGB, which is the same pipeline mechanics (single-channel intensity map → full RGB via ControlNet conditioning + LoRA-adapted UNet) with the physics-level ambiguity mostly removed** (a grayscale image is a deterministic, lossless-ish function of its RGB source, so there's far less "hallucination" required) **and the data problems removed entirely** (grayscale pairs can be derived from any RGB photo you already have — see §2 — with zero sensor cost, zero registration/parallax error, and perfect pixel alignment by construction, versus the real dual-camera parallax and resolution-mismatch problems documented for genuine thermal capture in the research report).

This is a deliberate **de-risking strategy**: prove the pipeline is correct and the LoRA/ControlNet recipe is sound on an easier version of the same problem, then re-attack the harder, physically ill-posed thermal case with a hardened pipeline and a known-good training recipe. Section 5 below is the roadmap back to thermal.

---

## 2. Everything Done So Far

### Dataset preparation

Four dataset classes exist, each processed by a small dedicated script but funneled into **one shared manifest schema** (`{conditioning_image, image, caption, class, stem, split}` JSONL) so the trainer never needs to know which source a pair came from:

- **Cars** and **Flowers** — the original grayscale-pipeline classes (`scripts/prepare_dataset.py`).
- **Desert** — heuristically captioned from each image's own color statistics (`prepare_controlnet_dataset.py`).
- **HD_Desert** — the newest, highest-resolution class (see §3).

Every prep script does the same disciplined things: matches pairs strictly by filename stem (mismatches are reported, not silently dropped), applies an **identical spatial transform to both images in a pair** (center-crop then LANCZOS resize to SD's native 512×512) so conditioning and target stay pixel-aligned, and performs a **seeded, stratified 90/10 train/val split** so results are reproducible run to run.

### Pairing grayscale and RGB images

`scripts/prepare_paired_dataset.py` turns a raw folder of RGB photos into a matched pair set: deterministic two-pass renaming (stages files under temporary names first, so a rename can never collide with and destroy a not-yet-processed file), then generates each grayscale twin via the ITU-R 601-2 luma transform (`convert("L")`), preserving EXIF orientation so a rotated source and its grayscale twin can't silently disagree, and re-encoding losslessly wherever the format allows. A verification pass confirms every pair matches 1:1 by filename and by resolution. This is the exact mechanism that produced the new 144-pair HD dataset (§3).

### Choosing Stable Diffusion v1.5

SD v1.5's UNet already encodes a broad prior over what natural images look like — textures, lighting, object semantics — learned from a training set far larger than this project could ever collect. It's also small enough (~860M UNet parameters) to run in fp16 on a 6GB laptop GPU, unlike newer, larger diffusion backbones. The VAE and CLIP text encoder are kept **frozen**: image compression and language understanding are domain-agnostic capabilities that don't need retraining for this task, so freezing them saves the entire training budget for the parts that actually need to change.

### Choosing ControlNet

Plain text-to-image diffusion has no mechanism to respect an *exact* input layout — it would ignore the input image's structure entirely. ControlNet solves this by injecting a second image-conditioned signal into the UNet's residual stream via trainable copies of the encoder blocks. It's normally trained for canny edges, depth maps, pose, or segmentation — **this project adapts it to condition on raw grayscale/thermal intensity directly**, a non-standard use validated empirically rather than following an existing recipe (see §4 for why that adaptation isn't trivial).

### Choosing LoRA

Fully fine-tuning the UNet means training on the order of 860M fp32 parameters — infeasible on 6GB VRAM and slow to iterate on even where it fits. LoRA freezes the base UNet and injects small trainable low-rank matrices into targeted projection layers, training a few percent of the parameters (the current pipeline's default: rank 8 on attention projections only — deliberately narrower than the diagnosed rank-16/dropout-0.1/feed-forward-included config from Phase 0, see §3–4) while preserving the base model's pretrained visual knowledge.

### Training the model

`scripts/train.py` is a from-scratch training loop, not the standard `diffusers` example script, built specifically for this project's constraints: dual learning-rate parameter groups (ControlNet and LoRA learn at different rates because they're solving different problems — ControlNet is learning a conditioning signal from nothing, LoRA is nudging an already-competent generator), linear warmup + cosine decay, fp16 mixed precision with gradient scaling, gradient accumulation to simulate a larger effective batch than 6GB permits, gradient checkpointing and xFormers to fit at all, and epsilon-prediction MSE diffusion loss. Every `validate_every` steps it renders a class-balanced conditioning/generated/ground-truth grid — because a diffusion loss curve alone is a weak signal (a model can produce a "reasonable" MSE while still generating garbage at inference time), so visual validation grids are the real health check.

### Fine-tuning

`train.py` supports **independently** resuming ControlNet and LoRA sub-models from any checkpoint — a deliberate design choice, not incidental. It's what makes it possible to warm-start from a trained ControlNet while refusing to propagate a known-bad LoRA into a new run (exactly what's being done for the HD-desert fine-tune, §3).

### Testing / inference

`scripts/infer.py` reconstructs a full `StableDiffusionControlNetPipeline` from the saved checkpoint, **merges** the LoRA into the UNet (`merge_and_unload`) for zero-overhead inference, swaps DDPM (training-only, needed for the noise-adding forward process) for the faster UniPC scheduler at generation time, and produces a labeled conditioning/generated/ground-truth comparison grid for visual QA. A separate memory-safe CLI (`scripts/optimized_inference.py`) adds live VRAM diagnostics and OOM-safe fallbacks for debugging outside the served API.

### Results so far

- **Phase 0 (thermal):** a complete ControlNet+LoRA run exists on 4,146 real thermal/RGB pairs; its ControlNet is usable, its LoRA is diagnosed-harmful and currently disabled in production.
- **Phase 1 (grayscale):** a working end-to-end pipeline — dataset prep → manifest → train → checkpoint/resume → infer — validated across four dataset classes, now being extended with a higher-quality 144-pair HD dataset (§3).
- **Beyond the model itself:** a served product exists around it — a FastAPI backend with async model loading, health-check gating, auto-best-of-N seed selection by sharpness metric, and a web frontend with drag-and-drop upload and before/after comparison. This is not a notebook-only project.

---

## 3. The New Work

- **A high-quality paired HD dataset.** 144 Color/Grey_scale pairs, natively ~4060×3045 (≈12MP) — substantially higher source resolution than the earlier Cars/Flowers/Desert data, giving more real detail to downsample from when training at 512×512, and headroom for training at higher resolutions later.
- **`prepare_paired_dataset.py` used to industrialize the pairing** rather than doing it by hand: content-hash dedup, deterministic sequential renaming, lossless-where-possible grayscale generation, and an automated verification pass confirming all 144 pairs matched with identical resolutions.
- **A new manifest builder, `scripts/prepare_hd_desert_dataset.py`**, matching the project's established per-class pattern (same heuristic HSV-based captioning approach as the Desert class — since no captioning model is wired into the project, each caption is derived programmatically from the image's own sky/ground hue-saturation-brightness statistics). Deliberately kept as a **standalone manifest**, separate from the shared multi-class one, so this fine-tune trains on exactly these 144 pairs.
- **A real bug caught and fixed live during this work:** one of the 144 images (≈200 megapixels) tripped Pillow's decompression-bomb guard and crashed the prep script outright. Fixed by explicitly raising `Image.MAX_IMAGE_PIXELS`, applying the same fix already established elsewhere in the codebase (`prepare_paired_dataset.py`) rather than a one-off patch.
- **A reasoned fine-tuning plan responding directly to the Phase-0 LoRA failure:** warm-start from `checkpoints/final_model/controlnet` (keep the trained structural-conditioning knowledge), but do **not** resume its LoRA — initialize a fresh rank-8 adapter (the pipeline's safer default, versus the diagnosed rank-16/dropout/wider-target-module config) at half the original learning rates, for a short ~500-step run sized to avoid overfitting a 144-image dataset.
- **A Colab execution path that respects the private, uncommitted checkpoint** without pushing anything new to GitHub: bundling `scripts/`, `checkpoints/final_model/`, and `requirements.txt` into a zip, uploaded once to Drive and unpacked in the Colab session — no git dependency for the parts that shouldn't be pushed.

---

## 4. "Did I Actually Build Something New, or Just Combine Pretrained Models?"

**Honest answer: the pretrained SD v1.5 weights, the ControlNet architecture, and the LoRA/PEFT technique are not original — and claiming otherwise would fall apart under any real technical question.** What's original is everything required to make those three components work together, correctly, on a genuinely non-standard task, under a hard resource constraint, as a served product. That's a longer list than it sounds like:

**1. A non-default conditioning adaptation.** ControlNet ships with recipes for canny edges, depth, pose, segmentation. Conditioning it on raw grayscale/thermal intensity instead is not a supported preset — it required understanding what ControlNet's residual-injection mechanism actually does structurally, to have a reasoned basis for believing it would transfer to a new conditioning modality, and then validating that empirically.

**2. A training pipeline built around the project's actual constraints, not a tutorial's.** Four dataset sources with different native resolutions, aspect ratios, and file extensions, unified behind one manifest schema the trainer is agnostic to. Independently resumable ControlNet/LoRA checkpoints — a specific design decision that most `train_controlnet.py`-style example scripts don't offer, and the exact mechanism that let the Phase-0 LoRA failure be excluded from new fine-tunes without discarding the trained ControlNet. Class-balanced validation sampling so a multi-class manifest doesn't silently validate on only the first class in the list. Portable relative paths so the same manifest runs unmodified on a Windows laptop and a Colab Linux VM.

**3. Diagnosing a real, non-obvious model failure with an actual controlled experiment.** The Phase-0 LoRA wasn't "retrained until it looked better" — it was isolated via a three-way ablation (ControlNet alone / ControlNet+LoRA / LoRA alone with conditioning scale zeroed) that pinpointed the damage to the adapter specifically, ruled out fp16-merge precision and prompt mismatch as causes, and left two specific, falsifiable root-cause hypotheses on record (`lr_lora` an order of magnitude above `lr_controlnet`; a PEFT + reentrant-gradient-checkpointing interaction). That's the scientific method applied to a black-box model — not guesswork.

**4. Systems engineering under a real constraint.** Fitting VAE + CLIP text encoder + UNet + ControlNet + LoRA deltas into 6GB of VRAM required fp16, gradient checkpointing, xFormers, gradient accumulation, and (for inference) attention/VAE slicing and tiling — each one a deliberate, explainable trade-off, not a framework default.

**5. Turning it into a served product.** An async-loading FastAPI backend with health-check gating (so the API can't 503 forever or accept requests before the model is ready), an auto-best-of-N generation mode, and a working frontend. Most ControlNet fine-tuning projects stop at a notebook; this one is deployed.

**Why this isn't trivial, concretely:** version interfaces across `diffusers`/`transformers`/`peft` have to line up exactly; latent-space vs. pixel-space normalization has to be split correctly (`[0,1]` for the ControlNet conditioning input, `[-1,1]` for the VAE-encoded target — get this wrong and training silently degrades); the freeze/train boundary has to be set correctly per component; and — critically — **a healthy-looking loss curve told nobody that the LoRA was broken.** Only pipeline-level, generation-level evaluation caught it. Building that evaluation discipline in the first place is engineering work most from-a-tutorial projects skip entirely.

**Skills this demonstrates:** applied deep learning (diffusion models, conditioning mechanisms, parameter-efficient fine-tuning), ML systems engineering (memory budgeting, mixed precision, checkpoint/resume design, reproducibility), data engineering (pairing, dedup, verification pipelines), root-cause debugging of non-deterministic systems, and full-stack integration (inference server + API + frontend).

---

## 5. Scaling Roadmap: Grayscale Prototype → Thermal Solution

```
   Thermal Image
        ↓
   AI Model
        ↓
   High-quality RGB Image
```

**Step 1 — done.** Prove the pipeline mechanics (dataset schema, training loop, resume/checkpoint hygiene, LoRA sizing) are correct on grayscale, where the physics-level ambiguity is minimized and data is cheap.

**Step 2 — in progress.** Push output fidelity with higher-quality paired data (the 144-pair HD desert set, §3) using the *same, unchanged* pipeline — this specifically validates that the pipeline scales with better data without needing code changes. Notably, `scripts/train.py`'s own header comment already says this explicitly: *"To reuse for the thermal dataset: just swap `dataset/dataset_manifest.jsonl`. No code changes needed."* — the handoff to thermal was designed in from the start.

**Step 3 — reintroduce thermal data.** Either revisit the original 4,146-pair Phase-0 set with the now-hardened pipeline and corrected LoRA recipe, or bring in a public thermal-visible benchmark dataset for more diverse conditions. Same manifest schema, same trainer — only the class config and captions change.

**Step 4 — the two-channel ControlNet upgrade.** This is the specific recommendation already worked out in `grayscale_thermal_colorization_research.md`: condition on **both** a visible/grayscale image (for sharp structure — texture and edges that thermal alone lacks) **and** a thermal image (for a physical, heat-based semantic hint — e.g., distinguishing a warm person from a visually-similar cool wall). This directly attacks the one-to-many ambiguity identified in §1, rather than accepting it as a hard ceiling.

**Step 5 — close the rigor gaps already identified in `02_Challenges_And_Problems_Report.md`.** Quantitative metrics (SSIM/PSNR/FID) instead of relying only on visual validation grids, LoRA merged at serve time, VAE tiling enabled in the production loader, and exact train/inference prompt consistency.

**Step 6 — real dual-sensor capture.** Address the parallax/registration problem the research report flags as the hardest part of genuine thermal+visible capture (two physically separate lenses), via either a calibrated rig with a registration step, or synthetic thermal simulation from RGB+depth to generate aligned training pairs at scale without new hardware.

**End state:** thermal image → two-channel ControlNet (thermal + optional visible structure) → SD UNet with a properly-sized, properly-validated LoRA → photorealistic RGB, served through the FastAPI/frontend stack that already exists today.

---

## 6. If Stable Diffusion, ControlNet, and LoRA Didn't Exist

| Approach | How it'd apply here | Advantages | Disadvantages |
|---|---|---|---|
| **Direct CNN regression** (encoder-decoder predicting RGB per pixel) | Simplest possible baseline | Fast, cheap, easy to train and debug | Regression-to-the-mean: desaturated, "safe," blurry colors; fundamentally mismatched to a one-to-many mapping problem (it can only output one deterministic answer) |
| **Autoencoders** | Compact latent representation of image content (this is literally what SD's own VAE already is) | Efficient representation learning; good building block | No generative/creative mechanism on its own; plain MSE reconstruction is blurry; needs an explicit conditioning + adversarial/perceptual loss bolted on to look photorealistic |
| **U-Net (standalone)** | Direct grayscale-in/RGB-out translation network | Skip connections preserve fine spatial detail (why SD's own denoiser is a U-Net variant); strong image-to-image backbone | No pretrained visual/world knowledge — all color/texture priors must be learned from this project's own (comparatively small) dataset; plain pixel loss again yields blurry, averaged output |
| **Pix2Pix** (conditional GAN, U-Net generator + PatchGAN discriminator) | Purpose-built for paired image-to-image translation; proven for colorization and even thermal→RGB in the literature | Adversarial loss forces sharp, realistic texture instead of blur; strong track record on exactly this task | Needs precisely aligned pairs — directly clashes with the real thermal/visible parallax problem; GAN training is notoriously unstable (mode collapse, delicate loss balancing); zero pretrained knowledge transfer, so needs much more data to reach the same quality |
| **CycleGAN** | Useful if paired data isn't available at all — unpaired thermal-domain and unpaired RGB-domain sets, linked by cycle-consistency loss | Doesn't require pixel-aligned pairs — more forgiving of the parallax problem | Weaker structural fidelity guarantees (cycle-consistency doesn't guarantee content is preserved — known to hallucinate/leak texture across domains); also unstable to train; no pretrained knowledge |
| **Diffusion from scratch** (own denoising U-Net + noise schedule, no pretrained SD) | Same generative mechanism this project already uses, minus the pretraining | Naturally suited to one-to-many mappings — can sample multiple plausible colorizations from the same input by varying seed (exactly what this project's seed control and auto-best-of-N already exploit); state-of-the-art output quality/diversity when it works | SD1.5's visual prior came from pretraining on billions of image-text pairs on large GPU clusters; replicating that from a random initialization on a dataset of hundreds-to-low-thousands of images on a single 6GB laptop GPU is not feasible — this is precisely why using a pretrained backbone is the rational choice, not a shortcut |
| **Transformer-based** (ViT-style or DiT-style diffusion backbone) | The direction the field is moving (e.g., later Stable Diffusion generations replace the U-Net with a transformer) | Can reach state-of-the-art quality; scales well with data and compute | Even more data/compute hungry to train from scratch than a CNN-based diffusion model; mature pretrained conditioning tooling (ControlNet-equivalents) for transformer backbones is a newer, less accessible ecosystem — effectively a non-starter for a single consumer-GPU project |

The throughline: **every from-scratch alternative either lacks a mechanism for the one-to-many ambiguity, lacks pretrained visual knowledge (and so needs far more data/compute than is available), or is unstable to train (GANs) — pretrained diffusion + ControlNet + LoRA is the only option in this list that gets generative diversity, strong pretrained priors, and single-GPU feasibility simultaneously.**

---

## 7. Why Using Pretrained Models Is Still Real Engineering Work

The overwhelming majority of applied ML work in industry is transfer learning and fine-tuning, not training from scratch — because replicating a foundation-scale visual prior requires data and compute that exist at only a handful of labs worldwide. The actual, hireable skill is competently **adapting, integrating, debugging, and productionizing** existing models — which is exactly what this project required: repurposing ControlNet for a conditioning modality it wasn't designed for, correctly setting the freeze/train boundary across five stacked model components, diagnosing why a trained adapter was actively harmful via controlled ablation rather than guesswork, and shipping the result as a served API with a frontend rather than a notebook cell.

The analogy that holds up under scrutiny: nobody expects an application engineer to write a filesystem or a database engine from scratch to be taken seriously as a systems engineer. The value is in correct system design, integration, and reliability engineering around powerful existing components — and this project has concrete, falsifiable evidence of exactly that kind of work: a non-standard conditioning input that had no existing recipe to copy, and a pretrained adapter that had to be diagnosed as broken and disabled rather than blindly trusted.

---

## 8. What Makes This Technically Challenging — Problems Solved

- **VRAM budgeting across five stacked models** (VAE, CLIP text encoder, UNet, ControlNet, LoRA deltas) on a 6GB laptop GPU — solved with fp16, gradient checkpointing, xFormers, gradient accumulation, and VAE tiling/slicing.
- **Windows-specific platform bugs**: PyTorch `DataLoader` multiprocessing incompatible with Windows' spawn-based process model (worked around with `num_workers=0`); a broken `SSL_CERT_FILE` environment variable silently breaking every HTTPS call to HuggingFace, cleared at startup.
- **A git-lfs footgun**: cloning without Git LFS installed leaves only pointer-file stubs for the model weights; the loader explicitly checks for real weight files (`.safetensors`/`.bin`/`.ckpt`), not just the presence of config files, before trusting a local path.
- **A non-standard ControlNet conditioning input** (raw grayscale/thermal intensity, not canny/depth/pose) with no established recipe to validate against.
- **A completed training run whose LoRA output was actively harmful** — required a controlled, three-way ablation to isolate, not a retrain-and-hope cycle; two specific candidate root causes documented rather than left as a mystery.
- **Reproducibility engineering**: seeded stratified train/val splits, a two-pass rename scheme that can't clobber files mid-batch, portable relative paths so a manifest built on Windows runs unmodified on a Colab Linux VM.
- **Multi-source dataset unification**: four classes with different native resolutions, aspect ratios, and file extensions normalized behind one manifest schema the trainer never has to special-case.
- **A live, real bug caught during this exact phase of work**: a ~200-megapixel image in the new HD dataset tripped Pillow's decompression-bomb guard and crashed the prep script; fixed by raising `MAX_IMAGE_PIXELS` consistent with a precedent already in the codebase.
- **Independently resumable ControlNet/LoRA checkpoints**, specifically so a known-bad adapter can be excluded from new fine-tunes without discarding a good ControlNet.
- **Full productionization**: async model loading with health-check gating, a memory-safe standalone inference CLI with live VRAM diagnostics for debugging outside the server context.

---

## 9. The Presentation Script

*Written to be read (or near-verbatim delivered) aloud — roughly 5–6 minutes. Pause points marked with a blank line.*

> Let me walk you through this project properly — what problem it solves, what I've actually built, and I want to be upfront: what's genuinely mine versus what's a pretrained component I'm using well.
>
> The core problem is this: a thermal infrared camera measures heat, not color. Its output is useful — it works in the dark, through fog, through smoke — but it doesn't look like the world a person or a normal camera sees. A person is a bright blob. A car is a warm silhouette. My project's goal is to take a thermal image and generate a plausible, photorealistic RGB image of that same scene — essentially teaching a model to imagine what a heat signature would look like in visible light. That matters because thermal sensing is used exactly where visible cameras fail: night operations, search-and-rescue, security, autonomous vehicles in poor visibility — and in every one of those cases, a translated RGB view is much more useful to a human operator, or to a downstream vision model, than a raw heat map.
>
> Now, here's the honest history, because I think it's actually the more interesting part. I didn't start with grayscale images by choice — I started with real thermal data. I had 4,146 paired thermal and RGB images, and I completed a full training run — Stable Diffusion, ControlNet, and a LoRA adapter, all trained on that data. It worked, in the sense that it finished and produced a checkpoint.
>
> But when I actually evaluated it properly, I found two separate problems, and I want to be precise about the difference between them. The first is a physics problem, not a code problem: two objects at the same temperature but different colors are literally indistinguishable in a thermal image. That's a one-to-many mapping — there's a hard ceiling on how accurate any model can be here, no matter how well it's trained. The second problem was something I found through actual debugging: my trained LoRA adapter was making things *worse*. I ran a controlled test — ControlNet alone, ControlNet with the LoRA, and the LoRA alone with the ControlNet's influence zeroed out — and the artifacts showed up specifically when the LoRA was involved. That told me the damage was in the adapter itself, not the merge, not the prompt, not corrupted weights. I disabled it in production and documented two specific hypotheses for what caused it.
>
> So I was facing two unknowns stacked on top of each other: is this hard because of physics, or is my pipeline actually buggy? I made a deliberate engineering decision to separate those. I switched to grayscale-to-RGB — same exact pipeline, same ControlNet-plus-LoRA mechanics — but with the physical ambiguity mostly removed, and, just as importantly, with the data problems removed too. I can generate a perfectly aligned grayscale-and-color pair from any photo I already have, with zero registration error — no dual-camera parallax problem, which is actually the hardest part of collecting real thermal-visible pairs. That let me prove the pipeline itself was solid before going back to fight the harder, genuinely ill-posed thermal problem.
>
> So what have I actually built. There's a dataset pipeline that takes raw image pairs and produces a unified, verified, reproducible training manifest — right now across four different sources with different resolutions and formats, all normalized behind one schema. There's a training script I wrote from scratch, not a tutorial script — it handles two different learning rates for the ControlNet and the LoRA because they're learning different things, it fits everything into six gigabytes of VRAM using mixed precision, gradient checkpointing, and gradient accumulation, and it renders a visual validation grid periodically, because I learned the hard way that a healthy loss curve does not mean the model is actually good. There's an inference script that merges the LoRA for fast serving and swaps in a faster sampler. And there's a full FastAPI backend and web frontend around all of it — this isn't a notebook, it's a served application with health checks and automatic best-of-N generation.
>
> Most recently, I built out a new high-resolution dataset — 144 pairs, about twelve megapixels each — and a matching preparation script, and while doing that I actually hit and fixed a real bug: one of the images was large enough to trip Pillow's decompression-bomb safety check and crash the script outright. I fixed it properly, consistent with a fix I'd already established elsewhere in the codebase, rather than patching around it. For the fine-tune itself, I'm deliberately resuming only the trained ControlNet from my earlier checkpoint, and starting the LoRA completely fresh, at a smaller rank and a lower learning rate — a direct response to the LoRA failure I diagnosed earlier, so I don't carry that problem forward into new work.
>
> Now, the question I know is coming: did I actually build something new, or did I just plug pretrained models together? I want to answer that honestly. The Stable Diffusion weights, the ControlNet architecture, and the LoRA technique — I didn't invent any of those, and I'm not going to pretend I did. What I built is everything required to make them work together correctly, on a task they weren't designed for, under a hard hardware constraint, as an actual working product. Conditioning ControlNet on raw grayscale or thermal intensity instead of edges or depth isn't a supported preset — there's no tutorial for that, I had to understand what ControlNet is structurally doing to have a reason to believe it would transfer, and then validate that it actually did. Getting five separate models to share six gigabytes of VRAM took a specific, deliberate stack of trade-offs I can explain individually. And diagnosing that a trained adapter was actively harmful — that required an actual controlled experiment, not retraining and hoping it would look better. I think the honest framing is: nobody says an engineer who builds a real system on top of a database engine or an operating system didn't build anything, because they didn't write the kernel. The value is in the system design, the integration, and knowing when a component is failing and why.
>
> Looking forward, the roadmap back to real thermal data is already designed into the code — the training script's own comments say explicitly that reusing it for a new dataset is a matter of swapping the manifest file, no code changes needed. The next real step is a two-channel ControlNet — conditioning on both the grayscale structure and the actual thermal heat map together, so the model has a physical anchor for color decisions instead of just guessing, which directly attacks that one-to-many ambiguity I mentioned earlier instead of just accepting it.
>
> And if none of these pretrained tools existed at all, I'd still have a path — a Pix2Pix-style conditional GAN is the closest classical equivalent for paired image translation, though it's much less forgiving of misaligned data and far more unstable to train. The honest reason I didn't go that route, or train a diffusion model completely from scratch, is that Stable Diffusion's visual knowledge came from pretraining at a scale — billions of images, large GPU clusters — that simply isn't replicable on my dataset and my single laptop GPU. Using a pretrained backbone well isn't a shortcut here. It's the only approach that's actually feasible at this scale, and making it work correctly is where the real engineering was.

---

*File location: `report/03_Project_Explanation_and_Presentation_Script.md`. Cross-references `01_Project_Progress_Report.md`, `02_Challenges_And_Problems_Report.md`, and `grayscale_thermal_colorization_research.md` — keep those in sync if project facts change (e.g., once the HD-desert fine-tune completes, update §3's status and §9's script accordingly).*
