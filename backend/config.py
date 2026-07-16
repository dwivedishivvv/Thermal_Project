# =============================================================================
# backend/config.py
# Central configuration — all paths, model settings, server settings.
# Edit this file instead of changing source code.
# =============================================================================

import os
from pathlib import Path

# ── Project Root ──────────────────────────────────────────────────────────────
# backend/ is one level inside Thermal_Project/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Model Paths ───────────────────────────────────────────────────────────────
# Stable Diffusion v1.5 base weights (local folder or HuggingFace repo id)
SD_MODEL_PATH = str(PROJECT_ROOT / "stable-diffusion-v1-5")

# ControlNet checkpoint — saved by training script
# Falls back to a known HuggingFace ControlNet if local file not found
CONTROLNET_LOCAL_PATH = str(PROJECT_ROOT / "controlnet-desert-model")
CONTROLNET_HF_FALLBACK = "lllyasviel/sd-controlnet-canny"   # public fallback for testing

# LoRA weights saved after training
LORA_WEIGHTS_PATH = str(PROJECT_ROOT / "checkpoints" / "grayscale_run" / "final_model" / "lora")

# ── Server Settings ───────────────────────────────────────────────────────────
HOST        = os.getenv("HOST", "0.0.0.0")
PORT        = int(os.getenv("PORT", 5000))
RELOAD      = os.getenv("RELOAD", "false").lower() == "true"   # dev hot-reload
LOG_LEVEL   = os.getenv("LOG_LEVEL", "info")

# Allowed origins for CORS (frontend URL)
# "*" allows all — restrict to specific domain in production
CORS_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "null",          # file:// origin (opening HTML directly)
    "*",             # allow all during development
]

# ── Inference Defaults ────────────────────────────────────────────────────────────
# Optimal settings for thermal-to-RGB translation:
#   guidance_scale   = 7.5  (CFG — do NOT go above 10, causes hallucinations)
#   num_steps        = 50   (quality/speed sweet spot; 30 is faster, 80+ diminishing returns)
#   controlnet_scale = 0.9  (0.8-1.0 range; 1.0 = hard structure lock, 0.9 = slight flexibility)
DEFAULT_GUIDANCE_SCALE    = 7.5
DEFAULT_NUM_STEPS         = 50
DEFAULT_CONTROLNET_SCALE  = 0.9
DEFAULT_SEED              = -1        # -1 = random (production default — real variety per request)

# Fixed seed for debugging/comparison runs (e.g. run_controlnet.py) — pass this
# explicitly as `seed=` when you need two generations to be comparable.
# Never used as DEFAULT_SEED so production requests keep getting fresh seeds.
DEBUG_SEED                = 42

MIN_STEPS   = 5
MAX_STEPS   = 100
MIN_GUIDANCE = 1.0
MAX_GUIDANCE = 20.0

# ── Image Settings ────────────────────────────────────────────────────────────
IMAGE_SIZE          = 512            # SD v1.5 native resolution
MAX_UPLOAD_MB       = 50             # Maximum upload file size
OUTPUT_FORMAT       = "PNG"          # Output image format
OUTPUT_QUALITY      = 95             # JPEG quality (ignored for PNG)

ALLOWED_EXTENSIONS = {
    "image/png", "image/jpeg", "image/jpg",
    "image/bmp", "image/tiff", "image/webp"
}

# ── Mixed Precision ───────────────────────────────────────────────────────────
# "fp16" recommended for GPU (saves VRAM). Use "no" for CPU-only.
TORCH_DTYPE = os.getenv("TORCH_DTYPE", "fp16")

# ── Output Directories ────────────────────────────────────────────────────────
OUTPUTS_DIR     = PROJECT_ROOT / "outputs" / "inference"
VALIDATION_DIR  = PROJECT_ROOT / "outputs" / "validation"
LOGS_DIR        = PROJECT_ROOT / "logs"

# Create directories if they don't exist
for d in [OUTPUTS_DIR, VALIDATION_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)
