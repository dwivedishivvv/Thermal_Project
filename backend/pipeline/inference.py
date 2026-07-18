# =============================================================================
# backend/pipeline/inference.py
# Runs the actual thermal → RGB generation given a loaded pipeline.
# =============================================================================

import logging
import random
import time
from dataclasses import dataclass, field
from typing import Optional, List

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class InferenceRequest:
    """All parameters for a single generation request."""
    image:             Image.Image   # Preprocessed conditioning image (RGB, 512x512)
    prompt:            str   = ""    # Subject-specific prompt (empty = use default)
    negative_prompt:   str   = ""    # Negative prompt (empty = use default)
    guidance_scale:    float = 7.5
    num_steps:         int   = 50
    controlnet_scale:  float = 0.9
    seed:              int   = -1    # -1 = random
    auto_best:         bool  = False
    num_candidates:    int   = 3


@dataclass
class InferenceResult:
    """Result returned after generation."""
    image:       Image.Image
    seed:        int
    elapsed_sec: float
    steps:       int
    guidance:    float


# ── Default Prompts ─────────────────────────────────────────────────────────
# Generic colorization prompt — works for any subject.
# Override per-request via InferenceRequest.prompt / negative_prompt.
# Must match the caption format the model was TRAINED on (see
# prepare_controlnet_dataset.py:build_caption) — the model follows these
# descriptors, so a prompt outside the training distribution weakens output.
# Training captions look like:
#   "a color photo of a desert landscape, golden sand dunes, clear sky,
#    soft diffuse lighting, photorealistic"
DEFAULT_POSITIVE_PROMPT = (
    "a color photo of a desert landscape, golden sand dunes, clear sky, "
    "soft diffuse lighting, photorealistic"
)

DEFAULT_NEGATIVE_PROMPT = (
    "blurry, low quality, distorted, watermark, text, logo, cartoon, "
    "painting, sketch, drawing, grayscale, monochrome, "
    "overexposed, underexposed, artifacts, noise, deformed, ugly"
)

# Subject-specific prompt presets (used by the frontend dropdown)
PROMPT_PRESETS = {
    "auto":    DEFAULT_POSITIVE_PROMPT,
    "car":     "a photorealistic RGB color photograph of a car, natural vehicle colors, sharp focus, high detail, DSLR photography",
    "flower":  "a photorealistic RGB color photograph of a flower, vivid natural petals, vibrant colors, sharp focus, high detail, DSLR photography, macro photography",
    "thermal": "a photorealistic RGB color photograph of an outdoor urban scene, natural street lighting, vivid and realistic colors, sharp focus, high detail, DSLR photography",
}

# ── Sharpness Metric ─────────────────────────────────────────────────────────
def _laplacian_sharpness(img: Image.Image) -> float:
    """
    Measure image sharpness using Laplacian variance.
    Higher = sharper (more detail). Used to pick best candidate in auto_best mode.
    """
    gray = np.array(img.convert("L"), dtype=np.float32)
    # Laplacian kernel
    laplacian = (
        np.roll(gray, 1, axis=0) + np.roll(gray, -1, axis=0) +
        np.roll(gray, 1, axis=1) + np.roll(gray, -1, axis=1) -
        4 * gray
    )
    return float(np.var(laplacian))



def _single_inference(pipeline, request: InferenceRequest, seed: int) -> tuple[Image.Image, float]:
    """
    Run a single inference pass with a fixed seed.
    Uses request.prompt if provided, otherwise falls back to DEFAULT_POSITIVE_PROMPT.
    """
    device = next(pipeline.unet.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)

    pos_prompt = request.prompt.strip()    if request.prompt    else DEFAULT_POSITIVE_PROMPT
    neg_prompt = request.negative_prompt.strip() if request.negative_prompt else DEFAULT_NEGATIVE_PROMPT

    start_time = time.time()
    with torch.inference_mode():
        output = pipeline(
            prompt=pos_prompt,
            negative_prompt=neg_prompt,
            image=request.image,
            controlnet_conditioning_scale=request.controlnet_scale,
            num_inference_steps=request.num_steps,
            guidance_scale=request.guidance_scale,
            generator=generator,
            height=request.image.height,
            width=request.image.width,
        )
    elapsed = time.time() - start_time
    return output.images[0], round(elapsed, 2)


def run_inference(pipeline, request: InferenceRequest) -> InferenceResult:
    """
    Run thermal-to-RGB inference.

    Normal mode:   generates 1 image with the given seed.
    Auto-Best mode: generates N candidate images with different seeds,
                    scores each by Laplacian sharpness, returns the sharpest.

    Args:
        pipeline: Loaded StableDiffusionControlNetPipeline
        request:  InferenceRequest with image and all parameters

    Returns:
        InferenceResult containing the best generated image and metadata
    """
    if request.auto_best:
        # ── Auto-Best: try N seeds, return sharpest ────────────────────────────
        n = max(2, min(request.num_candidates, 5))  # clamp 2–5
        seeds = [
            request.seed if (request.seed != -1 and i == 0) else random.randint(0, 2**31 - 1)
            for i in range(n)
        ]
        logger.info(
            f"Auto-Best mode | {n} candidates | "
            f"steps={request.num_steps} | guidance={request.guidance_scale} | "
            f"controlnet={request.controlnet_scale}"
        )

        best_image, best_seed, best_score, total_elapsed = None, seeds[0], -1.0, 0.0
        for i, seed in enumerate(seeds):
            logger.info(f"  Candidate {i+1}/{n} | seed={seed}")
            img, elapsed = _single_inference(pipeline, request, seed)
            total_elapsed += elapsed
            score = _laplacian_sharpness(img)
            logger.info(f"  Candidate {i+1}/{n} | sharpness={score:.1f} | elapsed={elapsed}s")
            if score > best_score:
                best_score, best_image, best_seed = score, img, seed

        logger.info(f"Auto-Best selected seed={best_seed} (sharpness={best_score:.1f}) | total={total_elapsed:.1f}s")
        return InferenceResult(
            image=best_image,
            seed=best_seed,
            elapsed_sec=round(total_elapsed, 2),
            steps=request.num_steps,
            guidance=request.guidance_scale,
        )

    else:
        # ── Normal single-seed inference ───────────────────────────────────────
        seed = request.seed if request.seed != -1 else random.randint(0, 2**31 - 1)
        logger.info(
            f"Inference started | steps={request.num_steps} | "
            f"guidance={request.guidance_scale} | "
            f"controlnet_scale={request.controlnet_scale} | "
            f"seed={seed}"
        )
        img, elapsed = _single_inference(pipeline, request, seed)
        logger.info(f"Inference complete | {elapsed:.2f}s | seed={seed}")
        return InferenceResult(
            image=img,
            seed=seed,
            elapsed_sec=elapsed,
            steps=request.num_steps,
            guidance=request.guidance_scale,
        )
