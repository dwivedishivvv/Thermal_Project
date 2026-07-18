"""
train.py -- Step 3: ControlNet + LoRA Training Script
======================================================
Trains ControlNet + LoRA adapters for grayscale-to-color image translation.

Architecture:
  Input:        Greyscale conditioning image  (3-ch, [0,1])
  ControlNet:   Pretrained sd-controlnet-canny (TRAINABLE)
  Base UNet:    SD v1.5 base weights           (FROZEN)
  LoRA:         Low-rank adapters on UNet attn (TRAINABLE, rank 8)
  VAE:          SD v1.5 VAE                    (FROZEN)
  Text Encoder: CLIP ViT-L/14                  (FROZEN)
  Scheduler:    DDPM (training) / UniPC (inference)

RTX 3050 VRAM settings (auto-enabled):
  - fp16 mixed precision
  - batch_size=1, grad_accum=8 (effective batch=8)
  - gradient checkpointing
  - xFormers memory-efficient attention (if installed)

To reuse for the thermal dataset: just swap dataset/dataset_manifest.jsonl.
No code changes needed.

Usage:
    python scripts/train.py [--batch_size 1] [--max_steps 4000] ...
    python scripts/train.py --max_steps 1   # 1-step smoke test
"""

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logger = logging.getLogger(__name__)


# =============================================================================
# Argument Parser
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Train ControlNet + LoRA for grayscale colorization")

    # -- Paths
    p.add_argument("--manifest",         default="dataset/dataset_manifest.jsonl")
    p.add_argument("--output_dir",       default="checkpoints/grayscale_run")
    p.add_argument("--base_model",       default="stable-diffusion-v1-5",
                   help="Local SD v1.5 folder or HF repo id")
    p.add_argument("--controlnet_model", default="lllyasviel/sd-controlnet-canny",
                   help="Pretrained ControlNet checkpoint (HF repo or local path)")

    # -- Resolution / batch
    p.add_argument("--resolution",       type=int,   default=512)
    p.add_argument("--batch_size",       type=int,   default=1,
                   help="Per-GPU batch size. Use 1 for RTX 3050.")
    p.add_argument("--grad_accum",       type=int,   default=8,
                   help="Gradient accumulation steps. Effective batch = batch_size * grad_accum.")
    p.add_argument("--num_workers",      type=int,   default=0,
                   help="DataLoader workers (0 = main process, required on Windows)")

    # -- Learning rates
    p.add_argument("--lr_controlnet",    type=float, default=1e-5)
    p.add_argument("--lr_lora",          type=float, default=1e-4)

    # -- LoRA
    p.add_argument("--lora_rank",        type=int,   default=8,
                   help="LoRA rank r (4-16 typical; 8 is a good default)")

    # -- Training length
    p.add_argument("--max_steps",        type=int,   default=4000)

    # -- Resume
    p.add_argument(
        "--resume_from_checkpoint", default=None,
        help="Resume from a checkpoint under --output_dir: a folder name like "
             "'step_002000' or 'final_model', an absolute path, or 'latest' to "
             "auto-pick the most recent step_* checkpoint. Restores ControlNet "
             "+ LoRA weights and continues global_step from the checkpoint name. "
             "Optimizer/scheduler state is NOT checkpointed, so momentum resets."
    )

    # -- Mixed precision / memory
    p.add_argument("--mixed_precision",  default="fp16", choices=["no", "fp16", "bf16"])
    p.add_argument("--gradient_checkpointing", action="store_true", default=True)
    p.add_argument("--no_gradient_checkpointing", dest="gradient_checkpointing",
                   action="store_false")

    # -- Logging / checkpointing
    p.add_argument("--checkpoint_every", type=int,   default=500)
    p.add_argument("--validate_every",   type=int,   default=250)
    p.add_argument("--val_samples",      type=int,   default=4)
    p.add_argument("--log_every",        type=int,   default=20)

    # -- Misc
    p.add_argument("--seed",             type=int,   default=42)

    return p.parse_args()


# =============================================================================
# Dataset
# =============================================================================

class ColorizationDataset(Dataset):
    """
    Loads (conditioning_image, target_image, caption) from the manifest.

    Normalization:
      conditioning_image:  [0, 1]    -- ControlNet input
      pixel_values:        [-1, 1]   -- VAE encoder input
    """

    def __init__(self, entries: list, resolution: int):
        self.entries    = entries
        self.resolution = resolution

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]

        cond = Image.open(entry["conditioning_image"]).convert("RGB")
        tgt  = Image.open(entry["image"]).convert("RGB")

        # Guard: resize if needed (should already be 512x512 from prepare_dataset.py)
        if cond.size != (self.resolution, self.resolution):
            cond = cond.resize((self.resolution, self.resolution), Image.LANCZOS)
        if tgt.size != (self.resolution, self.resolution):
            tgt  = tgt.resize((self.resolution, self.resolution), Image.LANCZOS)

        cond_arr = np.array(cond, dtype=np.float32) / 255.0        # [0.0, 1.0]
        tgt_arr  = np.array(tgt,  dtype=np.float32) / 127.5 - 1.0  # [-1.0, 1.0]

        return {
            "conditioning_image": torch.from_numpy(cond_arr).permute(2, 0, 1),
            "pixel_values":       torch.from_numpy(tgt_arr ).permute(2, 0, 1),
            "caption":            entry["caption"],
        }


def collate_fn(batch):
    return {
        "conditioning_image": torch.stack([b["conditioning_image"] for b in batch]),
        "pixel_values":       torch.stack([b["pixel_values"]       for b in batch]),
        "captions":           [b["caption"] for b in batch],
    }


# =============================================================================
# Tokenisation helper
# =============================================================================

def tokenize(captions, tokenizer, max_len=77):
    return tokenizer(
        captions,
        max_length=max_len,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    ).input_ids


# =============================================================================
# Checkpoint save / load
# =============================================================================

def save_checkpoint(controlnet, unet, out_dir: Path):
    """
    Save ControlNet (full diffusers format) and LoRA adapter (peft format)
    to separate subdirectories inside out_dir/.
    """
    cn_dir   = out_dir / "controlnet"
    lora_dir = out_dir / "lora"
    cn_dir.mkdir(parents=True, exist_ok=True)
    lora_dir.mkdir(parents=True, exist_ok=True)

    controlnet.save_pretrained(str(cn_dir))
    # peft save_pretrained saves ONLY the LoRA adapter (not the full UNet)
    unet.save_pretrained(str(lora_dir))
    logger.info(f"  Checkpoint saved -> {out_dir}")


# =============================================================================
# Validation inference
# =============================================================================

@torch.no_grad()
def run_validation(
    vae, text_encoder, tokenizer, unet, controlnet,
    noise_scheduler, val_entries, step, output_dir, n_samples, device, seed
):
    """
    Generate n_samples validation images and save a 3-row grid:
      Row 0: Conditioning (grey input)
      Row 1: Generated   (model output at current training step)
      Row 2: Ground truth (colour target)

    Uses DDIM with 20 steps for speed during training.
    Full 50-step UniPC is used only at final inference (infer.py).
    """
    from diffusers import StableDiffusionControlNetPipeline, DDIMScheduler

    logger.info(f"  [Validate] step={step} | n_samples={n_samples}")

    val_sched = DDIMScheduler.from_config(noise_scheduler.config)

    # The peft LoRA UNet is kept in fp32 during training for numerical stability,
    # but the inference pipeline expects fp16. Temporarily cast to fp16, then
    # restore to fp32 after validation so training can continue.
    unet.to(torch.float16)
    controlnet.to(torch.float16)

    # Build a pipeline from the current model state (already on device)
    pipe = StableDiffusionControlNetPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        controlnet=controlnet,
        scheduler=val_sched,
        safety_checker=None,
        requires_safety_checker=False,
        feature_extractor=None,
    )
    pipe.vae          = vae.to(device)
    pipe.text_encoder = text_encoder.to(device)
    pipe.unet         = unet.to(device)
    pipe.controlnet   = controlnet.to(device)

    val_dir = output_dir / "validation"
    val_dir.mkdir(parents=True, exist_ok=True)

    # Spread samples across classes. Taking val_entries[:n] instead shows only the
    # first class in the manifest (Cars), hiding Desert/Flowers from every grid.
    by_class = {}
    for e in val_entries:
        by_class.setdefault(e.get("class", "?"), []).append(e)
    samples, i = [], 0
    while len(samples) < n_samples and any(v[i:] for v in by_class.values()):
        for entries in by_class.values():
            if i < len(entries) and len(samples) < n_samples:
                samples.append(entries[i])
        i += 1
    logger.info(f"  [Validate] classes: {[s.get('class') for s in samples]}")

    gen     = torch.Generator(device=device).manual_seed(seed)

    cell = 256  # thumbnail size per cell
    n    = len(samples)
    grid = Image.new("RGB", (n * cell, 3 * cell), color=(20, 20, 20))

    for col_i, entry in enumerate(samples):
        cond_pil = Image.open(entry["conditioning_image"]).convert("RGB")
        tgt_pil  = Image.open(entry["image"]).convert("RGB")

        result = pipe(
            prompt=entry["caption"],
            negative_prompt=(
                "grayscale, black and white, monochrome, "
                "low quality, artifacts, blurry"
            ),
            image=cond_pil,
            num_inference_steps=20,
            guidance_scale=7.5,
            generator=gen,
        )
        gen_pil = result.images[0]

        for row_i, img in enumerate([cond_pil, gen_pil, tgt_pil]):
            thumb = img.resize((cell, cell), Image.LANCZOS)
            grid.paste(thumb, (col_i * cell, row_i * cell))

    grid_path = val_dir / f"val_step_{step:06d}.png"
    grid.save(grid_path)
    logger.info(f"  [Validate] Grid -> {grid_path}")

    del pipe
    torch.cuda.empty_cache()

    # Restore back to fp32 so training gradients remain numerically stable
    unet.to(torch.float32)
    controlnet.to(torch.float32)


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()

    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(message)s",
        level=logging.INFO,
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    # ── Paths ──────────────────────────────────────────────────────────────────
    project_root  = Path(__file__).resolve().parent.parent
    manifest_path = project_root / args.manifest
    output_dir    = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Resolve resume checkpoint (if requested) ──────────────────────────────
    # NOTE: resolved relative to --output_dir (not a hardcoded local path), so
    # this works whether --output_dir is local or a mounted Google Drive path.
    resume_dir  = None
    resume_step = 0
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint == "latest":
            candidates = sorted(
                (p for p in output_dir.glob("step_*") if p.name.split("_")[-1].isdigit()),
                key=lambda p: int(p.name.split("_")[-1]),
            )
            if candidates:
                resume_dir = candidates[-1]
            elif (output_dir / "final_model").exists():
                resume_dir = output_dir / "final_model"
            else:
                logger.warning(
                    f"--resume_from_checkpoint=latest but no checkpoints found in "
                    f"{output_dir}; starting fresh."
                )
        else:
            candidate = Path(args.resume_from_checkpoint)
            resume_dir = candidate if candidate.is_absolute() else output_dir / candidate
            if not resume_dir.exists():
                logger.error(f"--resume_from_checkpoint path not found: {resume_dir}")
                sys.exit(1)

        if resume_dir is not None:
            if resume_dir.name == "final_model":
                resume_step = args.max_steps
                logger.info(
                    f"Resuming from {resume_dir} (treated as a completed run at "
                    f"max_steps={args.max_steps}) -- raise --max_steps to continue further."
                )
            else:
                try:
                    resume_step = int(resume_dir.name.split("_")[-1])
                except ValueError:
                    resume_step = 0
                logger.info(f"Resuming from checkpoint: {resume_dir} (step {resume_step})")

    # Resolve SD model path: local folder first, then HF.
    # IMPORTANT: git-clone without Git LFS gives config files but no weights.
    # We must check for actual weight files (.safetensors / .bin), not just configs.
    sd_local = project_root / args.base_model

    def _has_weights(folder: Path) -> bool:
        """Return True only if the subfolder contains actual model weight files."""
        if not folder.exists():
            return False
        return bool(
            list(folder.glob("*.safetensors")) +
            list(folder.glob("*.bin")) +
            list(folder.glob("*.ckpt"))
        )

    sd_has_weights = (
        (sd_local / "model_index.json").exists()
        and _has_weights(sd_local / "unet")
        and _has_weights(sd_local / "text_encoder")
        and _has_weights(sd_local / "vae")
    )
    sd_path = str(sd_local) if sd_has_weights else "runwayml/stable-diffusion-v1-5"
    if not sd_has_weights:
        logger.warning(
            f"Local SD weights not found in {sd_local}\n"
            "  (git-cloned without Git LFS -- only config files present)\n"
            "  Falling back to HuggingFace: runwayml/stable-diffusion-v1-5"
        )
    logger.info(f"SD model: {sd_path}")

    # ── Device / AMP ───────────────────────────────────────────────────────────
    device  = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = (args.mixed_precision == "fp16" and device == "cuda")

    if device == "cuda":
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        gpu_name = torch.cuda.get_device_properties(0).name
        logger.info(f"GPU: {gpu_name}  |  VRAM: {vram_gb:.1f} GB")
        if vram_gb < 5.5:
            logger.warning(
                f"Low VRAM ({vram_gb:.1f} GB)! "
                "If you hit OOM: try --lora_rank 4 or --resolution 384."
            )
    else:
        logger.warning("No CUDA -- training on CPU will be very slow.")

    eff_batch = args.batch_size * args.grad_accum
    logger.info(f"Device: {device} | AMP: {use_amp} | Effective batch: {eff_batch}")

    # ── Seed ───────────────────────────────────────────────────────────────────
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    # ── Load manifest ──────────────────────────────────────────────────────────
    if not manifest_path.exists():
        logger.error(f"Manifest not found: {manifest_path}  -- run prepare_dataset.py first.")
        sys.exit(1)

    def _resolve(p: str) -> str:
        """Relative manifest paths resolve against project_root (portable across
        machines); absolute paths (older entries) pass through unchanged."""
        path = Path(p)
        return str(path) if path.is_absolute() else str(project_root / path)

    train_entries, val_entries = [], []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            e = json.loads(line.strip())
            e["conditioning_image"] = _resolve(e["conditioning_image"])
            e["image"]              = _resolve(e["image"])
            (val_entries if e.get("split") == "val" else train_entries).append(e)
    logger.info(f"Manifest: {len(train_entries)} train | {len(val_entries)} val")

    # ── Import diffusers + peft ────────────────────────────────────────────────
    try:
        from diffusers import (
            AutoencoderKL,
            ControlNetModel,
            DDPMScheduler,
            UNet2DConditionModel,
        )
        from transformers import CLIPTextModel, CLIPTokenizer
        from peft import LoraConfig, get_peft_model
    except ImportError as e:
        logger.error(f"Missing dep: {e}  -- pip install diffusers transformers peft")
        sys.exit(1)

    # ── Load models ────────────────────────────────────────────────────────────
    amp_dtype = torch.float16 if use_amp else torch.float32

    logger.info("Loading CLIP tokenizer + text encoder (frozen)...")
    tokenizer    = CLIPTokenizer.from_pretrained(sd_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(sd_path, subfolder="text_encoder", torch_dtype=amp_dtype)
    text_encoder.requires_grad_(False)

    logger.info("Loading VAE (frozen)...")
    vae = AutoencoderKL.from_pretrained(sd_path, subfolder="vae", torch_dtype=amp_dtype)
    vae.requires_grad_(False)

    logger.info("Loading UNet in float32 (LoRA must be fp32)...")
    unet = UNet2DConditionModel.from_pretrained(sd_path, subfolder="unet", torch_dtype=torch.float32)
    unet.requires_grad_(False)   # base weights frozen; LoRA adapters will train

    logger.info(f"Loading ControlNet: {args.controlnet_model}")
    resume_cn_dir = resume_dir / "controlnet" if resume_dir is not None else None
    if resume_cn_dir is not None and resume_cn_dir.exists():
        logger.info(f"  Resuming ControlNet from checkpoint: {resume_cn_dir}")
        controlnet = ControlNetModel.from_pretrained(str(resume_cn_dir), torch_dtype=torch.float32)
    else:
        controlnet = ControlNetModel.from_pretrained(args.controlnet_model, torch_dtype=torch.float32)
    controlnet.requires_grad_(True)

    # ── Wrap UNet with LoRA ────────────────────────────────────────────────────
    resume_lora_dir = resume_dir / "lora" if resume_dir is not None else None
    if resume_lora_dir is not None and (resume_lora_dir / "adapter_config.json").exists():
        logger.info(f"Resuming LoRA adapter from: {resume_lora_dir}")
        from peft import PeftModel
        unet = PeftModel.from_pretrained(unet, str(resume_lora_dir), is_trainable=True)
    else:
        logger.info(f"Applying fresh LoRA (rank={args.lora_rank}) to UNet attention layers...")
        lora_config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_rank,   # alpha = r is the stable standard
            init_lora_weights="gaussian",
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        )
        unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()

    # ── Gradient checkpointing ─────────────────────────────────────────────────
    if args.gradient_checkpointing:
        try:
            unet.base_model.model.enable_gradient_checkpointing()
        except AttributeError:
            unet.enable_gradient_checkpointing()
        controlnet.enable_gradient_checkpointing()
        logger.info("Gradient checkpointing: ON (saves VRAM, ~20pct slower)")

    # ── xFormers ──────────────────────────────────────────────────────────────
    try:
        unet.enable_xformers_memory_efficient_attention()
        controlnet.enable_xformers_memory_efficient_attention()
        logger.info("xFormers: ON")
    except Exception:
        logger.info("xFormers: unavailable, using standard attention")

    # ── Move to device ─────────────────────────────────────────────────────────
    vae.to(device)
    text_encoder.to(device)
    unet.to(device)
    controlnet.to(device)

    # ── Noise scheduler (DDPM for training) ───────────────────────────────────
    noise_scheduler = DDPMScheduler.from_pretrained(sd_path, subfolder="scheduler")

    # ── Optimizer (two param groups: different LRs) ────────────────────────────
    cn_params   = [p for p in controlnet.parameters() if p.requires_grad]
    lora_params = [p for p in unet.parameters()       if p.requires_grad]
    logger.info(f"Trainable: ControlNet={sum(p.numel() for p in cn_params):,}  |  "
                f"LoRA={sum(p.numel() for p in lora_params):,}")

    optimizer = torch.optim.AdamW(
        [
            {"params": cn_params,   "lr": args.lr_controlnet},
            {"params": lora_params, "lr": args.lr_lora},
        ],
        betas=(0.9, 0.999),
        weight_decay=1e-2,
        eps=1e-8,
    )

    # Cosine decay with linear warmup
    warmup = min(200, args.max_steps // 20)
    def lr_lambda(step):
        if step < warmup:
            return float(step) / float(max(1, warmup))
        p = float(step - warmup) / float(max(1, args.max_steps - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * p)))

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler       = torch.cuda.amp.GradScaler(enabled=use_amp)

    # ── DataLoader ─────────────────────────────────────────────────────────────
    train_ds = ColorizationDataset(train_entries, args.resolution)
    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device == "cuda"),
    )

    # ── Loss CSV log ───────────────────────────────────────────────────────────
    loss_log = output_dir / "loss_log.csv"
    with open(loss_log, "w") as f:
        f.write("step,loss\n")

    # ── Training loop ──────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info(f"  START: {args.max_steps} steps | effective batch={eff_batch}")
    logger.info(f"  LR: controlnet={args.lr_controlnet} | lora={args.lr_lora}")
    logger.info(f"  Checkpoint every {args.checkpoint_every} | Validate every {args.validate_every}")
    logger.info("=" * 60)

    unet.train()
    controlnet.train()
    optimizer.zero_grad()

    global_step  = resume_step
    accum_count  = 0
    running_loss = 0.0
    data_iter    = iter(train_dl)

    if resume_step:
        logger.info(f"Continuing training: step {resume_step} -> {args.max_steps}")

    while global_step < args.max_steps:

        # Cycle through dataset if exhausted
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_dl)
            batch = next(data_iter)

        conditioning = batch["conditioning_image"].to(device)  # (B, 3, H, W)  [0,1]
        pixel_values = batch["pixel_values"].to(device)        # (B, 3, H, W)  [-1,1]
        input_ids    = tokenize(batch["captions"], tokenizer).to(device)

        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):

            # 1. Encode colour target to latents (VAE encoder, frozen)
            with torch.no_grad():
                latents = vae.encode(
                    pixel_values.to(dtype=vae.dtype)
                ).latent_dist.sample() * vae.config.scaling_factor

            # 2. Sample noise and a random diffusion timestep
            noise     = torch.randn_like(latents)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps,
                (latents.shape[0],), device=device
            ).long()

            # 3. Add noise to latents (forward diffusion process)
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            # 4. Get text embeddings (text encoder, frozen)
            with torch.no_grad():
                encoder_hidden_states = text_encoder(input_ids)[0]

            # 5. ControlNet forward: extract structural residuals from grey image
            #    The grey conditioning image tells ControlNet where edges/structure are.
            down_block_res, mid_block_res = controlnet(
                noisy_latents.to(controlnet.dtype),
                timesteps,
                encoder_hidden_states=encoder_hidden_states.to(controlnet.dtype),
                controlnet_cond=conditioning.to(controlnet.dtype),
                return_dict=False,
            )

            # 6. UNet forward: predict the noise using ControlNet residuals
            #    LoRA adapters modify the UNet attention to learn colorization.
            noise_pred = unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=encoder_hidden_states,
                down_block_additional_residuals=[r.to(unet.dtype) for r in down_block_res],
                mid_block_additional_residual=mid_block_res.to(unet.dtype),
            ).sample

            # 7. Epsilon prediction loss (predict the noise that was added)
            loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")
            loss = loss / args.grad_accum   # normalise for accumulation

        # Backward
        scaler.scale(loss).backward()
        accum_count += 1

        # Optimizer step after accumulating grad_accum batches
        if accum_count % args.grad_accum == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(cn_params + lora_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            lr_scheduler.step()
            optimizer.zero_grad()

            global_step += 1
            raw_loss     = loss.item() * args.grad_accum

            running_loss = (0.95 * running_loss + 0.05 * raw_loss) if global_step > 1 else raw_loss

            with open(loss_log, "a") as f:
                f.write(f"{global_step},{raw_loss:.6f}\n")

            if global_step % args.log_every == 0 or global_step == 1:
                logger.info(
                    f"Step {global_step:>5}/{args.max_steps}  "
                    f"loss={raw_loss:.4f}  ema={running_loss:.4f}  "
                    f"lr_cn={optimizer.param_groups[0]['lr']:.2e}  "
                    f"lr_lora={optimizer.param_groups[1]['lr']:.2e}"
                )

            # Validation grid
            if global_step % args.validate_every == 0 and val_entries:
                unet.eval()
                controlnet.eval()
                try:
                    run_validation(
                        vae, text_encoder, tokenizer, unet, controlnet,
                        noise_scheduler, val_entries,
                        step=global_step, output_dir=output_dir,
                        n_samples=args.val_samples, device=device, seed=args.seed,
                    )
                except Exception as err:
                    logger.warning(f"Validation failed (non-fatal): {err}")
                unet.train()
                controlnet.train()

            # Checkpoint
            if global_step % args.checkpoint_every == 0:
                save_checkpoint(controlnet, unet, output_dir / f"step_{global_step:06d}")

    # ── Final model ────────────────────────────────────────────────────────────
    final_dir = output_dir / "final_model"
    logger.info(f"Saving final model -> {final_dir}")
    save_checkpoint(controlnet, unet, final_dir)
    logger.info("TRAINING COMPLETE.")
    logger.info(f"Loss log: {loss_log}")


if __name__ == "__main__":
    main()
