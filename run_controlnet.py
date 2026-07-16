"""
run_controlnet.py -- Manual one-off test: colorize a desert grayscale image and
save a (grayscale | real | generated) comparison JPG.

This reuses the SAME pipeline construction (ControlNet + LoRA, via
backend.pipeline.loader) and the SAME defaults (via backend.config) that the
FastAPI server uses for /api/generate -- so a manual run here reflects what
the app actually produces, instead of drifting via separately hardcoded
settings.
"""

import os
import sys

from diffusers.utils import load_image
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.config import (
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_NUM_STEPS,
    DEFAULT_CONTROLNET_SCALE,
    DEBUG_SEED,
    IMAGE_SIZE,
)
from backend.pipeline.inference import InferenceRequest, run_inference
from backend.pipeline.loader import get_pipeline, load_pipeline


def main():
    test_image_path = r"D:\Thermal_Project\dataset\data\Desert\Grey Scale Desert\desert.0.jpg"
    real_image_path = r"D:\Thermal_Project\dataset\data\Desert\Desert color\desert.0.jpg"

    if not os.path.exists(test_image_path):
        print(f"Error: Could not find test image {test_image_path}")
        return
    if not os.path.exists(real_image_path):
        print(f"Error: Could not find real image {real_image_path}")
        return

    print("Loading pipeline (ControlNet + LoRA, same construction as the backend server)...")
    load_pipeline()
    pipeline = get_pipeline()

    condition_image = load_image(test_image_path).resize((IMAGE_SIZE, IMAGE_SIZE)).convert("RGB")

    print(
        "Colorizing with backend defaults "
        f"(guidance={DEFAULT_GUIDANCE_SCALE}, steps={DEFAULT_NUM_STEPS}, "
        f"controlnet_scale={DEFAULT_CONTROLNET_SCALE}, seed={DEBUG_SEED})..."
    )
    request = InferenceRequest(
        image=condition_image,
        guidance_scale=DEFAULT_GUIDANCE_SCALE,
        num_steps=DEFAULT_NUM_STEPS,
        controlnet_scale=DEFAULT_CONTROLNET_SCALE,
        seed=DEBUG_SEED,
    )
    result = run_inference(pipeline, request)

    real_image = load_image(real_image_path).resize((IMAGE_SIZE, IMAGE_SIZE)).convert("RGB")
    generated  = result.image.resize((IMAGE_SIZE, IMAGE_SIZE)).convert("RGB")

    comparison = Image.new("RGB", (IMAGE_SIZE * 3, IMAGE_SIZE))
    comparison.paste(condition_image, (0, 0))                # Left:   Grayscale
    comparison.paste(real_image, (IMAGE_SIZE, 0))             # Middle: Real RGB
    comparison.paste(generated, (IMAGE_SIZE * 2, 0))          # Right:  Generated

    output_path = r"D:\Thermal_Project\colorized_comparison_desert.jpg"
    comparison.save(output_path)

    print(f"\nSuccess! Comparison (Grayscale | Real | Generated) saved to: {output_path}")
    print(f"Seed used: {result.seed} | elapsed: {result.elapsed_sec}s")


if __name__ == "__main__":
    main()
