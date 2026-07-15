import argparse
import json
import logging
import math
import sys
import random
import cv2
from pathlib import Path
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

def calculate_psnr(img1: Image.Image, img2: Image.Image) -> float:
    """Calculate Peak Signal-to-Noise Ratio between two PIL images."""
    arr1 = np.array(img1.convert("RGB")).astype(np.float64)
    arr2 = np.array(img2.convert("RGB")).astype(np.float64)
    if arr1.shape != arr2.shape:
        # Resize arr2 to match arr1 if there's a mismatch
        img2_resized = img2.resize(img1.size, Image.LANCZOS)
        arr2 = np.array(img2_resized.convert("RGB")).astype(np.float64)
    
    mse = np.mean((arr1 - arr2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * math.log10(255.0 / math.sqrt(mse))


def load_model_pipeline(checkpoint_dir: Path, base_model_path: str, device="cuda"):
    """Loads the ControlNet + LoRA pipeline."""
    logger.info("Loading model pipeline...")
    from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler, UNet2DConditionModel
    from peft import PeftModel

    dtype = torch.float16 if device == "cuda" else torch.float32
    
    cn_dir = checkpoint_dir / "controlnet"
    lora_dir = checkpoint_dir / "lora"
    
    if not cn_dir.exists() or not lora_dir.exists():
        raise FileNotFoundError(f"Missing controlnet/ or lora/ inside {checkpoint_dir}. Train model first.")

    controlnet = ControlNetModel.from_pretrained(str(cn_dir), torch_dtype=dtype)
    unet = UNet2DConditionModel.from_pretrained(base_model_path, subfolder="unet", torch_dtype=torch.float32)
    unet = PeftModel.from_pretrained(unet, str(lora_dir))
    unet = unet.merge_and_unload().to(dtype)

    pipeline = StableDiffusionControlNetPipeline.from_pretrained(
        base_model_path,
        controlnet=controlnet,
        unet=unet,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipeline.scheduler = UniPCMultistepScheduler.from_config(pipeline.scheduler.config)
    pipeline = pipeline.to(device)

    try:
        pipeline.enable_xformers_memory_efficient_attention()
    except Exception:
        pass
    if device == "cuda":
        pipeline.enable_attention_slicing(1)
        
    return pipeline

def main():
    parser = argparse.ArgumentParser(description="Test and refine the model on validation data.")
    parser.add_argument("--manifest", default="dataset/dataset_manifest.jsonl", help="Dataset manifest file")
    parser.add_argument("--checkpoint", default="checkpoints/grayscale_run/final_model", help="Path to trained model")
    parser.add_argument("--base_model", default="stable-diffusion-v1-5", help="Path to base SD 1.5 model")
    parser.add_argument("--num_samples", type=int, default=10, help="Number of test images to evaluate")
    parser.add_argument("--mode", choices=["test", "refine"], default="test", help="Mode: test (evaluate current params) or refine (grid search for best params)")
    parser.add_argument("--output_dir", default="outputs/test_and_refine", help="Directory to save test outputs")
    parser.add_argument("--enhance", action="store_true", help="Apply CLAHE and prompt enrichment to test improvements")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    project_root = Path(__file__).resolve().parent.parent
    manifest_path = project_root / args.manifest
    checkpoint_path = project_root / args.checkpoint
    output_dir = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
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
        logger.warning(f"Local SD weights not found in {sd_local} -- falling back to HuggingFace.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # 1. Load Validation Data ONLY
    logger.info("Loading validation data from manifest...")
    val_items = []
    with open(manifest_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            if item.get("split") == "val":
                val_items.append(item)
                
    if not val_items:
        logger.error("No validation data found! Make sure 'split': 'val' items exist in the manifest.")
        sys.exit(1)
        
    logger.info(f"Found {len(val_items)} validation samples. Sampling {args.num_samples} for {args.mode}.")
    # Use a fixed seed for reproducibility across runs
    random.seed(42)
    sample_items = random.sample(val_items, min(args.num_samples, len(val_items)))

    # 2. Load Pipeline
    pipeline = load_model_pipeline(checkpoint_path, sd_path, device=device)
    
    # 3. Test or Refine
    if args.mode == "test":
        logger.info("--- TEST MODE ---")
        if args.enhance:
            logger.info("Enhancements ENABLED: CLAHE preprocessing and Prompt Enrichment")
        avg_psnr = run_evaluation(pipeline, sample_items, output_dir, device, steps=50, g_scale=5.0, c_scale=1.0, enhance=args.enhance)
        logger.info(f"Test Complete. Average PSNR: {avg_psnr:.2f} dB")
        
    elif args.mode == "refine":
        logger.info("--- REFINE MODE (Hyperparameter Grid Search) ---")
        # Define grid
        guidance_scales = [5.0, 7.5, 10.0]
        controlnet_scales = [0.7, 0.9, 1.0]
        
        best_psnr = 0
        best_params = {}
        
        for g_scale in guidance_scales:
            for c_scale in controlnet_scales:
                logger.info(f"Evaluating cfg={g_scale}, control_scale={c_scale} ...")
                # Use a small number of steps for grid search to speed it up
                psnr = run_evaluation(pipeline, sample_items, output_dir, device, steps=20, g_scale=g_scale, c_scale=c_scale, save_images=False)
                logger.info(f"Result: cfg={g_scale}, control_scale={c_scale} -> PSNR={psnr:.2f}")
                
                if psnr > best_psnr:
                    best_psnr = psnr
                    best_params = {"guidance_scale": g_scale, "controlnet_scale": c_scale}
                    
        logger.info(f"\nRefinement Complete. Best PSNR: {best_psnr:.2f} dB")
        logger.info(f"Optimal Parameters to use during inference:")
        logger.info(f"  --guidance_scale {best_params['guidance_scale']}")
        logger.info(f"  --controlnet_scale {best_params['controlnet_scale']}")
        
        # Save refinement report
        with open(output_dir / "refinement_report.txt", "w") as f:
            f.write(f"Refinement Results (Average PSNR on {len(sample_items)} val samples):\n")
            f.write(f"Best PSNR: {best_psnr:.2f} dB\n")
            f.write(f"Optimal Guidance Scale: {best_params['guidance_scale']}\n")
            f.write(f"Optimal ControlNet Scale: {best_params['controlnet_scale']}\n")

def run_evaluation(pipeline, items, out_dir, device, steps=50, g_scale=7.5, c_scale=0.9, save_images=True, enhance=False):
    total_psnr = 0.0
    generator = torch.Generator(device=device).manual_seed(42)
    
    for i, item in enumerate(items):
        cond_path = item["conditioning_image"]
        target_path = item["image"]
        
        cond_img = Image.open(cond_path).convert("L").convert("RGB").resize((512, 512), Image.LANCZOS)
        
        if enhance:
            # Apply CLAHE to lightness channel
            img_np = np.array(cond_img)
            lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            cl = clahe.apply(l)
            limg = cv2.merge((cl,a,b))
            img_enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
            cond_img = Image.fromarray(img_enhanced)
            
            prompt = item["caption"] + ", 8k resolution, highly detailed, vivid natural colors, sharp focus, DSLR photography"
            negative_prompt = "grayscale, black and white, monochrome, low quality, artifacts, blurry, washed out, deformed, noise, flat colors"
        else:
            prompt = item["caption"]
            negative_prompt = "grayscale, black and white, monochrome, low quality, artifacts, blurry"

        target_img = Image.open(target_path).convert("RGB").resize((512, 512), Image.LANCZOS)
        
        result = pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=cond_img,
            num_inference_steps=steps,
            guidance_scale=g_scale,
            controlnet_conditioning_scale=c_scale,
            generator=generator,
        )
        gen_img = result.images[0]
        
        psnr = calculate_psnr(target_img, gen_img)
        total_psnr += psnr
        
        if save_images:
            stem = Path(target_path).stem
            suffix = "_enhanced" if enhance else ""
            save_path = out_dir / f"test_{stem}_cfg{g_scale}_cscale{c_scale}{suffix}_psnr{psnr:.1f}.png"
            gen_img.save(save_path)
            
    return total_psnr / len(items)

if __name__ == "__main__":
    main()
