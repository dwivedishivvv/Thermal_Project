"""
infer.py -- Step 4: Inference Script
======================================
Runs colorization inference using the trained ControlNet + LoRA pipeline.

Pipeline (exactly as specified):
  Greyscale Image
       |
       v
  [ControlNet]  -- extracts structure/edges --> conditioning signal
                                                      |
  [Text Encoder] -- encodes prompt --------->         v
                                           [SD v1.5 UNet + LoRA]
                                                      |
                                          [UniPC Scheduler x 50 steps]
                                                      |
                                                 VAE decode
                                                      |
                                              RGB Output Image

Usage:
    # Single image
    python scripts/infer.py --input_image path/to/grey.png --checkpoint checkpoints/grayscale_run/final_model

    # With ground truth for comparison
    python scripts/infer.py --input_image grey.png --ground_truth colour.png --checkpoint ...

    # Override prompt (e.g. for flowers)
    python scripts/infer.py --input_image flower.png --prompt "a photo of a flower, natural colors, photorealistic"
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
from PIL import Image

logger = logging.getLogger(__name__)


# =============================================================================
# Arguments
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Colorization inference: ControlNet + LoRA")

    p.add_argument("--input_image",    required=True,
                   help="Path to greyscale (or thermal) input image")
    p.add_argument("--ground_truth",   default=None,
                   help="Optional path to ground truth colour image (adds a third column to output)")
    p.add_argument("--checkpoint",     default="checkpoints/grayscale_run/final_model",
                   help="Directory containing controlnet/ and lora/ subdirectories")
    p.add_argument("--base_model",     default="stable-diffusion-v1-5",
                   help="Local SD v1.5 folder or HF repo id")
    p.add_argument("--output_dir",     default="outputs/inference")
    p.add_argument("--prompt",         default="a photo of a car, natural colors, photorealistic")
    p.add_argument("--negative_prompt",
                   default="grayscale, black and white, monochrome, low quality, artifacts, blurry")
    p.add_argument("--num_steps",      type=int,   default=50,
                   help="UniPC inference steps (50 = high quality)")
    p.add_argument("--guidance_scale", type=float, default=7.5,
                   help="Classifier-free guidance scale (7.5 = default; >10 can hallucinate)")
    p.add_argument("--controlnet_scale", type=float, default=0.9,
                   help="ControlNet conditioning scale (0.9 = slight flexibility; 1.0 = hard lock)")
    p.add_argument("--seed",           type=int,   default=42)
    p.add_argument("--resolution",     type=int,   default=512)

    return p.parse_args()


# =============================================================================
# Image helpers
# =============================================================================

def load_and_preprocess(path: str, resolution: int, as_conditioning: bool) -> Image.Image:
    """
    Load and preprocess an image for inference.
      as_conditioning=True  (grey input):  RGBA/RGB/L -> L -> RGB  (true 3-ch grey)
      as_conditioning=False (colour target): RGBA/RGB  -> RGB        (strip alpha)
    Resizes to resolution x resolution with LANCZOS.
    """
    img = Image.open(path)
    if as_conditioning:
        img = img.convert("L").convert("RGB")
    else:
        img = img.convert("RGB")
    if img.size != (resolution, resolution):
        img = img.resize((resolution, resolution), Image.LANCZOS)
    return img


def build_comparison_grid(
    cond: Image.Image,
    gen:  Image.Image,
    gt:   Image.Image | None = None,
    cell: int = 512,
) -> Image.Image:
    """
    Build a side-by-side comparison image.
      Without GT: [Conditioning | Generated]           (2 columns)
      With GT:    [Conditioning | Generated | GT]      (3 columns)

    Each image is shown at cell x cell pixels.
    A thin label bar is added at the top of each column.
    """
    labels = ["Conditioning (input)", "Generated", "Ground Truth"]
    images = [cond, gen]
    if gt is not None:
        images.append(gt)
    n = len(images)

    label_h = 28
    grid    = Image.new("RGB", (n * cell, cell + label_h), (20, 20, 20))

    try:
        from PIL import ImageDraw, ImageFont
        draw = ImageDraw.Draw(grid)
        # Try to load a system font; fall back to default if unavailable
        try:
            font = ImageFont.truetype("arial.ttf", 14)
        except Exception:
            font = ImageFont.load_default()

        for i, lbl in enumerate(labels[:n]):
            x = i * cell + 8
            draw.text((x, 6), lbl, fill=(220, 220, 220), font=font)
    except Exception:
        pass   # Labels are cosmetic; skip if PIL drawing fails

    for i, img in enumerate(images):
        thumb = img.resize((cell, cell), Image.LANCZOS)
        grid.paste(thumb, (i * cell, label_h))

    return grid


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

    project_root = Path(__file__).resolve().parent.parent
    checkpoint   = project_root / args.checkpoint
    output_dir   = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Resolve SD model path: check for actual weight files, not just config.
    # Local folder may be a git-clone without Git LFS (weights not pulled).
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
    )
    sd_path = str(sd_local) if sd_has_weights else "runwayml/stable-diffusion-v1-5"
    if not sd_has_weights:
        logger.warning(
            f"Local SD weights not found in {sd_local} "
            "-- falling back to HuggingFace."
        )
    logger.info(f"SD model: {sd_path}")

    # ── Verify checkpoint exists ───────────────────────────────────────────────
    cn_dir   = checkpoint / "controlnet"
    lora_dir = checkpoint / "lora"
    for d, label in [(cn_dir, "controlnet"), (lora_dir, "lora")]:
        if not d.exists():
            logger.error(f"Checkpoint missing: {d}  (run train.py first)")
            sys.exit(1)

    # ── Device ────────────────────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype  = torch.float16 if device == "cuda" else torch.float32
    logger.info(f"Device: {device}")

    # ── Imports ────────────────────────────────────────────────────────────────
    try:
        from diffusers import (
            StableDiffusionControlNetPipeline,
            ControlNetModel,
            UniPCMultistepScheduler,
            UNet2DConditionModel,
        )
        from peft import PeftModel
    except ImportError as e:
        logger.error(f"Missing dep: {e}  -- pip install diffusers peft")
        sys.exit(1)

    # ── Load ControlNet ────────────────────────────────────────────────────────
    logger.info(f"Loading ControlNet from: {cn_dir}")
    controlnet = ControlNetModel.from_pretrained(str(cn_dir), torch_dtype=dtype)

    # ── Load UNet + LoRA ───────────────────────────────────────────────────────
    logger.info("Loading UNet base weights...")
    unet = UNet2DConditionModel.from_pretrained(sd_path, subfolder="unet", torch_dtype=torch.float32)

    logger.info(f"Applying LoRA from: {lora_dir}")
    unet = PeftModel.from_pretrained(unet, str(lora_dir))

    logger.info("Merging LoRA into UNet weights (faster inference)...")
    unet = unet.merge_and_unload()  # fuse LoRA deltas into base weights; no peft overhead
    unet = unet.to(dtype)

    # ── Build pipeline ─────────────────────────────────────────────────────────
    logger.info("Building StableDiffusionControlNetPipeline...")
    pipeline = StableDiffusionControlNetPipeline.from_pretrained(
        sd_path,
        controlnet=controlnet,
        unet=unet,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )

    # Use UniPC scheduler (faster + higher quality than DDPM/DDIM at same steps)
    pipeline.scheduler = UniPCMultistepScheduler.from_config(pipeline.scheduler.config)
    pipeline = pipeline.to(device)

    # VRAM optimizations
    try:
        pipeline.enable_xformers_memory_efficient_attention()
        logger.info("xFormers: ON")
    except Exception:
        pass
    if device == "cuda":
        pipeline.enable_attention_slicing(1)

    # ── Load + preprocess input image ─────────────────────────────────────────
    logger.info(f"Loading input: {args.input_image}")
    cond_img = load_and_preprocess(args.input_image, args.resolution, as_conditioning=True)

    gt_img = None
    if args.ground_truth:
        logger.info(f"Loading ground truth: {args.ground_truth}")
        gt_img = load_and_preprocess(args.ground_truth, args.resolution, as_conditioning=False)

    # ── Run inference ──────────────────────────────────────────────────────────
    logger.info(
        f"Inference: {args.num_steps} steps | "
        f"guidance={args.guidance_scale} | controlnet_scale={args.controlnet_scale}"
    )
    generator = torch.Generator(device=device).manual_seed(args.seed)

    result = pipeline(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        image=cond_img,
        num_inference_steps=args.num_steps,
        guidance_scale=args.guidance_scale,
        controlnet_conditioning_scale=args.controlnet_scale,
        generator=generator,
    )
    gen_img = result.images[0]

    # ── Save outputs ───────────────────────────────────────────────────────────
    stem = Path(args.input_image).stem

    # Save the generated image alone
    gen_path = output_dir / f"{stem}_colorized.png"
    gen_img.save(gen_path)
    logger.info(f"Generated image -> {gen_path}")

    # Save the comparison grid
    grid = build_comparison_grid(cond_img, gen_img, gt_img)
    grid_path = output_dir / f"{stem}_comparison.png"
    grid.save(grid_path)
    logger.info(f"Comparison grid  -> {grid_path}")

    logger.info("Inference complete.")


if __name__ == "__main__":
    main()
