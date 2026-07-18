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

# Trained model from the Colab ControlNet+LoRA run (scripts/train.py).
# Downloaded from Drive as final_model/ containing controlnet/ and lora/.
# Both must come from the SAME run — a ControlNet and LoRA trained separately
# were never optimized against each other and will degrade output.
TRAINED_MODEL_DIR = PROJECT_ROOT / "final_model"

# ControlNet checkpoint — saved by training script
# Falls back to a known HuggingFace ControlNet if local file not found
CONTROLNET_LOCAL_PATH = str(TRAINED_MODEL_DIR / "controlnet")
CONTROLNET_HF_FALLBACK = "lllyasviel/sd-controlnet-canny"   # public fallback for testing

# LoRA weights saved after training
LORA_WEIGHTS_PATH = str(TRAINED_MODEL_DIR / "lora")

# LoRA is DISABLED — the 1500-step Colab run produced a harmful adapter.
# Verified 2026-07-17 on dataset/processed/Desert/conditioning/desert.0.png:
#   trained ControlNet alone      -> correct structure, plausible colors, clean
#   trained ControlNet + this LoRA -> blocky, oversaturated orange artifacts
#   this LoRA alone (controlnet_scale=0) -> same artifacts, so the damage is in
#                                           the adapter, not the ControlNet
# Ruled out as causes: fp16 merge (fp32-merge is identical), prompt, scheduler,
# step count, controlnet_scale. Adapter tensors are numerically clean (no
# NaN/Inf, max|w|=0.58) — training produced bad weights, they are not corrupted.
# Root cause still open; likely candidates are lr_lora=1e-4 (10x lr_controlnet)
# and/or the PEFT + reentrant gradient-checkpointing interaction in train.py.
# Flip back to True to A/B a re-trained adapter.
USE_LORA = False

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
