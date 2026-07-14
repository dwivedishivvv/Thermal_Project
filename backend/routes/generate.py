# =============================================================================
# backend/routes/generate.py
# POST /api/generate — Core endpoint: receives thermal image, returns RGB.
#
# Request  (multipart/form-data):
#   image             : UploadFile  — thermal IR image
#   guidance_scale    : float       — CFG scale (default 7.5)
#   num_steps         : int         — denoising steps (default 30)
#   controlnet_scale  : float       — ControlNet weight (default 1.0)
#   seed              : int         — -1 for random
#
# Response:
#   image/png  — generated RGB image (binary stream)
#   OR
#   application/json with error detail on failure
# =============================================================================

import logging
import time
from datetime import datetime

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response, JSONResponse

from backend.config import (
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_NUM_STEPS,
    DEFAULT_CONTROLNET_SCALE,
    DEFAULT_SEED,
    MIN_STEPS, MAX_STEPS,
    MIN_GUIDANCE, MAX_GUIDANCE,
    IMAGE_SIZE,
    OUTPUT_FORMAT,
    OUTPUTS_DIR,
    MAX_UPLOAD_MB,
)
from backend.pipeline.loader import get_pipeline, is_pipeline_ready
from backend.pipeline.inference import InferenceRequest, run_inference
from backend.utils.image_utils import (
    load_image_from_bytes,
    preprocess_for_controlnet,
    postprocess_output,
    image_to_bytes,
    save_image,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/api/generate")
async def generate_rgb(
    image:            UploadFile = File(..., description="Greyscale or thermal image"),
    prompt:           str        = Form("",   description="Positive prompt (empty = auto)"),
    negative_prompt:  str        = Form("",   description="Negative prompt (empty = auto)"),
    guidance_scale:   float      = Form(DEFAULT_GUIDANCE_SCALE),
    num_steps:        int        = Form(DEFAULT_NUM_STEPS),
    controlnet_scale: float      = Form(DEFAULT_CONTROLNET_SCALE),
    seed:             int        = Form(DEFAULT_SEED),
    auto_best:        bool       = Form(False),
    num_candidates:   int        = Form(3),
):
    """
    Main generation endpoint.

    Flow:
      1. Validate pipeline is ready
      2. Validate + read uploaded file
      3. Preprocess thermal image → ControlNet conditioning
      4. Run Stable Diffusion + ControlNet + LoRA inference
      5. Postprocess result
      6. Save to disk (for logging/audit)
      7. Return PNG binary response
    """
    request_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
    logger.info(f"[{request_id}] Generation request received | file={image.filename}")

    # ── Step 1: Pipeline readiness check ─────────────────────────────────────
    if not is_pipeline_ready():
        raise HTTPException(
            status_code=503,
            detail="AI pipeline is still loading. Please wait a moment and try again."
        )

    # ── Step 2: Validate parameters ───────────────────────────────────────────
    guidance_scale   = max(MIN_GUIDANCE, min(MAX_GUIDANCE, guidance_scale))
    num_steps        = max(MIN_STEPS,    min(MAX_STEPS,    num_steps))
    controlnet_scale = max(0.0,          min(2.0,          controlnet_scale))

    # ── Step 3: Validate + read file ─────────────────────────────────────────
    content_type = image.content_type or "application/octet-stream"
    file_data    = await image.read()
    file_size    = len(file_data)

    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    if file_size > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {file_size / 1e6:.1f} MB. Maximum: {MAX_UPLOAD_MB} MB."
        )

    if file_size == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    logger.info(f"[{request_id}] File: {image.filename} | size={file_size / 1024:.1f} KB | type={content_type}")

    # ── Step 4: Load + preprocess image ──────────────────────────────────────
    try:
        raw_image = load_image_from_bytes(file_data)
        logger.info(f"[{request_id}] Original size: {raw_image.size}")

        conditioning_image = preprocess_for_controlnet(raw_image, size=IMAGE_SIZE)
        logger.info(f"[{request_id}] Preprocessed to: {conditioning_image.size}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Image processing error: {e}")

    # ── Step 5: Run AI inference ──────────────────────────────────────────────
    try:
        pipeline = get_pipeline()

        infer_request = InferenceRequest(
            image=conditioning_image,
            prompt=prompt,
            negative_prompt=negative_prompt,
            guidance_scale=guidance_scale,
            num_steps=num_steps,
            controlnet_scale=controlnet_scale,
            seed=seed,
            auto_best=auto_best,
            num_candidates=max(2, min(num_candidates, 5)),
        )

        result = run_inference(pipeline, infer_request)

    except RuntimeError as e:
        logger.error(f"[{request_id}] Runtime error during inference: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {str(e)}"
        )
    except Exception as e:
        logger.error(f"[{request_id}] Unexpected error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected error during generation: {str(e)}"
        )

    # ── Step 6: Postprocess ───────────────────────────────────────────────────
    output_image = postprocess_output(result.image)

    # ── Step 7: Save to disk ──────────────────────────────────────────────────
    output_filename = f"{request_id}_seed{result.seed}.png"
    try:
        save_image(output_image, OUTPUTS_DIR, output_filename)
    except Exception as save_err:
        logger.warning(f"[{request_id}] Could not save to disk: {save_err}")

    # ── Step 8: Return PNG response ───────────────────────────────────────────
    png_bytes = image_to_bytes(output_image, fmt=OUTPUT_FORMAT)

    logger.info(
        f"[{request_id}] Done | elapsed={result.elapsed_sec}s | "
        f"seed={result.seed} | output_size={len(png_bytes) / 1024:.1f} KB"
    )

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={
            "X-Generation-Seed":    str(result.seed),
            "X-Inference-Steps":    str(result.steps),
            "X-Guidance-Scale":     str(result.guidance),
            "X-Elapsed-Seconds":    str(result.elapsed_sec),
            "X-Request-ID":         request_id,
            "Content-Disposition":  f'inline; filename="rgb_{request_id}.png"',
        }
    )
