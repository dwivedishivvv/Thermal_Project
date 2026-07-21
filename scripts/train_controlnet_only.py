"""
train_controlnet_only.py
========================
Fine-tunes ONLY the ControlNet model on HD desert images.
  - LoRA: DISABLED (UNet is completely frozen)
  - Base SD v1.5 UNet:  FROZEN
  - Base SD v1.5 VAE:   FROZEN
  - CLIP Text Encoder:  FROZEN
  - ControlNet weights: TRAINABLE  ← the only thing trained

Designed to resume from the existing checkpoint at:
    checkpoints/final_model/controlnet/

and write new checkpoints to:
    checkpoints/hd_desert_controlnet/

Usage:
    python scripts/train_controlnet_only.py
    python scripts/train_controlnet_only.py --max_steps 3000 --lr 5e-6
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
    p = argparse.ArgumentParser(description="Fine-tune ControlNet only on HD desert images")

    # Paths
    p.add_argument("--manifest",          default="dataset/hd_desert_manifest.jsonl",
                   help="Path to the HD desert manifest (relative to project root)")
    p.add_argument("--output_dir",        default="checkpoints/hd_desert_controlnet",
                   help="Where to save checkpoints")
    p.add_argument("--base_model",        default="stable-diffusion-v1-5",
                   help="Local SD v1.5 folder or HF repo id")
    p.add_argument("--controlnet_model",  default="checkpoints/final_model/controlnet",
                   help="Your existing trained ControlNet checkpoint to resume from")

    # Resolution / batch
    p.add_argument("--resolution",        type=int,   default=512)
    p.add_argument("--batch_size",        type=int,   default=1)
    p.add_argument("--grad_accum",        type=int,   default=4,
                   help="Gradient accumulation steps. Effective batch = batch_size * grad_accum.")
    p.add_argument("--num_workers",       type=int,   default=2,
                   help="DataLoader workers. Use 0 on Windows, 2 on Colab.")

    # Learning rate
    p.add_argument("--lr",                type=float, default=5e-6,
                   help="ControlNet learning rate (fine-tune: keep low, 1e-6 to 1e-5)")

    # Training length
    p.add_argument("--max_steps",         type=int,   default=2000,
                   help="Total training steps. ~15 epochs on 130 desert images at step=2000.")

    # Mixed precision / memory
    p.add_argument("--mixed_precision",   default="fp16", choices=["no", "fp16", "bf16"])
    p.add_argument("--gradient_checkpointing", action="store_true", default=True)

    # Logging / checkpointing
    p.add_argument("--checkpoint_every",  type=int,   default=500)
    p.add_argument("--validate_every",    type=int,   default=250)
    p.add_argument("--val_samples",       type=int,   default=4)
    p.add_argument("--log_every",         type=int,   default=20)
    p.add_argument("--seed",              type=int,   default=42)

    return p.parse_args()


# =============================================================================
# Dataset
# =============================================================================

class DesertDataset(Dataset):
    """Loads (grayscale conditioning, color target, caption) from the manifest."""

    def __init__(self, entries: list, resolution: int):
        self.entries    = entries
        self.resolution = resolution

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]

        cond = Image.open(entry["conditioning_image"]).convert("RGB")
        tgt  = Image.open(entry["image"]).convert("RGB")

        if cond.size != (self.resolution, self.resolution):
            cond = cond.resize((self.resolution, self.resolution), Image.LANCZOS)
        if tgt.size != (self.resolution, self.resolution):
            tgt  = tgt.resize((self.resolution, self.resolution), Image.LANCZOS)

        cond_arr = np.array(cond, dtype=np.float32) / 255.0         # [0.0, 1.0]  for ControlNet
        tgt_arr  = np.array(tgt,  dtype=np.float32) / 127.5 - 1.0   # [-1.0, 1.0] for VAE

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

def tokenize(captions, tokenizer):
    return tokenizer(
        captions,
        max_length=77,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    ).input_ids


# =============================================================================
# Save / Validate
# =============================================================================

def save_checkpoint(controlnet, out_dir: Path):
    """Save ControlNet weights in diffusers format."""
    out_dir.mkdir(parents=True, exist_ok=True)
    controlnet.save_pretrained(str(out_dir))
    logger.info(f"  Checkpoint saved -> {out_dir}")


@torch.no_grad()
def run_validation(
    vae, text_encoder, tokenizer, unet, controlnet,
    noise_scheduler, val_entries, step, output_dir, n_samples, device, seed
):
    """Generate a validation grid: grayscale | generated | ground truth."""
    from diffusers import StableDiffusionControlNetPipeline, DDIMScheduler

    logger.info(f"  [Validate] step={step} | n_samples={n_samples}")

    val_sched = DDIMScheduler.from_config(noise_scheduler.config)

    # Cast to fp16 for inference, then restore fp32 for continued training
    unet.to(torch.float16)
    controlnet.to(torch.float16)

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

    samples = val_entries[:n_samples]

    gen  = torch.Generator(device=device).manual_seed(seed)
    cell = 256
    n    = len(samples)
    grid = Image.new("RGB", (n * cell, 3 * cell), color=(20, 20, 20))

    for col_i, entry in enumerate(samples):
        cond_pil = Image.open(entry["conditioning_image"]).convert("RGB")
        tgt_pil  = Image.open(entry["image"]).convert("RGB")

        result = pipe(
            prompt=entry["caption"],
            negative_prompt="grayscale, black and white, monochrome, low quality, blurry",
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
    logger.info(f"  [Validate] Grid saved -> {grid_path}")

    del pipe
    torch.cuda.empty_cache()

    # Restore fp32 for training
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

    project_root  = Path(__file__).resolve().parent.parent
    manifest_path = project_root / args.manifest
    output_dir    = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Resolve SD model path: local folder first, then HF
    sd_local = project_root / args.base_model

    def _has_weights(folder: Path) -> bool:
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
            f"Local SD weights not found in {sd_local}. "
            "Falling back to HuggingFace: runwayml/stable-diffusion-v1-5"
        )
    logger.info(f"SD model: {sd_path}")

    # Device / AMP
    device  = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = (args.mixed_precision == "fp16" and device == "cuda")

    if device == "cuda":
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        gpu_name = torch.cuda.get_device_properties(0).name
        logger.info(f"GPU: {gpu_name}  |  VRAM: {vram_gb:.1f} GB")
    else:
        logger.warning("No CUDA -- training on CPU will be extremely slow!")

    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    # Load manifest
    if not manifest_path.exists():
        logger.error(f"Manifest not found: {manifest_path} -- run prepare_hd_desert_dataset.py first.")
        sys.exit(1)

    def _resolve(p: str) -> str:
        path = Path(p)
        return str(path) if path.is_absolute() else str(project_root / path)

    train_entries, val_entries = [], []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            e = json.loads(line.strip())
            e["conditioning_image"] = _resolve(e["conditioning_image"])
            e["image"]              = _resolve(e["image"])
            (val_entries if e.get("split") == "val" else train_entries).append(e)

    logger.info(f"Dataset: {len(train_entries)} train | {len(val_entries)} val (HD desert only)")

    # Import diffusers
    try:
        from diffusers import (
            AutoencoderKL,
            ControlNetModel,
            DDPMScheduler,
            UNet2DConditionModel,
        )
        from transformers import CLIPTextModel, CLIPTokenizer
    except ImportError as e:
        logger.error(f"Missing dependency: {e}  -- pip install diffusers transformers")
        sys.exit(1)

    amp_dtype = torch.float16 if use_amp else torch.float32

    logger.info("Loading CLIP tokenizer + text encoder (frozen)...")
    tokenizer    = CLIPTokenizer.from_pretrained(sd_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(sd_path, subfolder="text_encoder", torch_dtype=amp_dtype)
    text_encoder.requires_grad_(False)

    logger.info("Loading VAE (frozen)...")
    vae = AutoencoderKL.from_pretrained(sd_path, subfolder="vae", torch_dtype=amp_dtype)
    vae.requires_grad_(False)

    logger.info("Loading UNet (frozen — no LoRA)...")
    unet = UNet2DConditionModel.from_pretrained(sd_path, subfolder="unet", torch_dtype=torch.float32)
    unet.requires_grad_(False)   # completely frozen, no LoRA

    # Resolve ControlNet checkpoint
    cn_path = project_root / args.controlnet_model
    if not cn_path.exists():
        cn_path_str = args.controlnet_model   # try as HF repo or absolute path
    else:
        cn_path_str = str(cn_path)

    logger.info(f"Loading ControlNet from: {cn_path_str}")
    controlnet = ControlNetModel.from_pretrained(cn_path_str, torch_dtype=torch.float32)
    controlnet.requires_grad_(True)   # ← ONLY trainable component

    trainable_params = sum(p.numel() for p in controlnet.parameters() if p.requires_grad)
    logger.info(f"Trainable parameters (ControlNet only): {trainable_params:,}")
    logger.info("UNet: FROZEN | VAE: FROZEN | CLIP: FROZEN | LoRA: DISABLED")

    # Gradient checkpointing
    if args.gradient_checkpointing:
        controlnet.enable_gradient_checkpointing()
        logger.info("Gradient checkpointing: ON")

    # xFormers
    try:
        unet.enable_xformers_memory_efficient_attention()
        controlnet.enable_xformers_memory_efficient_attention()
        logger.info("xFormers: ON")
    except Exception:
        logger.info("xFormers: unavailable, using standard attention")

    # Move to device
    vae.to(device)
    text_encoder.to(device)
    unet.to(device)
    controlnet.to(device)

    # Noise scheduler
    noise_scheduler = DDPMScheduler.from_pretrained(sd_path, subfolder="scheduler")

    # Optimizer — ControlNet only
    cn_params = [p for p in controlnet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        cn_params,
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=1e-2,
        eps=1e-8,
    )

    # Cosine LR with linear warmup
    warmup = min(100, args.max_steps // 20)
    def lr_lambda(step):
        if step < warmup:
            return float(step) / float(max(1, warmup))
        p = float(step - warmup) / float(max(1, args.max_steps - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * p)))

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler       = torch.cuda.amp.GradScaler(enabled=use_amp)

    # DataLoader
    train_ds = DesertDataset(train_entries, args.resolution)
    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device == "cuda"),
    )

    # Loss log
    loss_log = output_dir / "loss_log.csv"
    with open(loss_log, "w") as f:
        f.write("step,loss\n")

    eff_batch = args.batch_size * args.grad_accum
    logger.info("=" * 60)
    logger.info(f"  START: {args.max_steps} steps | effective batch={eff_batch}")
    logger.info(f"  LR (ControlNet): {args.lr}")
    logger.info(f"  Dataset: HD desert only ({len(train_entries)} train images)")
    logger.info(f"  Checkpoint every {args.checkpoint_every} | Validate every {args.validate_every}")
    logger.info("=" * 60)

    unet.eval()        # UNet stays in eval mode — completely frozen
    controlnet.train()
    optimizer.zero_grad()

    global_step  = 0
    accum_count  = 0
    running_loss = 0.0
    data_iter    = iter(train_dl)

    while global_step < args.max_steps:

        # Cycle through dataset if exhausted
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_dl)
            batch = next(data_iter)

        conditioning = batch["conditioning_image"].to(device)   # (B, 3, H, W) [0,1]
        pixel_values = batch["pixel_values"].to(device)          # (B, 3, H, W) [-1,1]
        input_ids    = tokenize(batch["captions"], tokenizer).to(device)

        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):

            # 1. Encode color target to latents
            with torch.no_grad():
                latents = vae.encode(
                    pixel_values.to(dtype=vae.dtype)
                ).latent_dist.sample() * vae.config.scaling_factor

            # 2. Sample noise and timestep
            noise     = torch.randn_like(latents)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps,
                (latents.shape[0],), device=device
            ).long()

            # 3. Forward diffusion (add noise)
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            # 4. Text embeddings (frozen)
            with torch.no_grad():
                encoder_hidden_states = text_encoder(input_ids)[0]

            # 5. ControlNet forward pass (TRAINABLE)
            down_block_res, mid_block_res = controlnet(
                noisy_latents.to(controlnet.dtype),
                timesteps,
                encoder_hidden_states=encoder_hidden_states.to(controlnet.dtype),
                controlnet_cond=conditioning.to(controlnet.dtype),
                return_dict=False,
            )

            # 6. UNet forward (FROZEN — used only to compute the loss signal)
            with torch.no_grad():
                noise_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    down_block_additional_residuals=[r.to(unet.dtype) for r in down_block_res],
                    mid_block_additional_residual=mid_block_res.to(unet.dtype),
                ).sample

            # 7. Loss
            loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")
            loss = loss / args.grad_accum

        # Backward — only ControlNet gets gradients
        scaler.scale(loss).backward()
        accum_count += 1

        if accum_count % args.grad_accum == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(cn_params, 1.0)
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
                    f"lr={optimizer.param_groups[0]['lr']:.2e}"
                )

            # Validation
            if global_step % args.validate_every == 0 and val_entries:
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
                controlnet.train()

            # Checkpoint
            if global_step % args.checkpoint_every == 0:
                save_checkpoint(controlnet, output_dir / f"step_{global_step:06d}")

    # Final model
    final_dir = output_dir / "final_model"
    logger.info(f"Saving final ControlNet -> {final_dir}")
    save_checkpoint(controlnet, final_dir)
    logger.info("TRAINING COMPLETE.")
    logger.info(f"Loss log: {loss_log}")


if __name__ == "__main__":
    main()
