# =============================================================================
# backend/pipeline/loader.py
# Loads the AI pipeline ONCE at server startup and keeps it in memory.
# Handles 3 scenarios:
#   A) Local trained ControlNet exists → use it
#   B) No local ControlNet, internet available → download from HuggingFace
#   C) No local ControlNet, no internet → initialize fresh ControlNet from SD UNet
# =============================================================================

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from diffusers import ControlNetModel

import torch

logger = logging.getLogger(__name__)

# Global pipeline singleton — loaded once, reused for every request
_pipeline = None
_pipeline_ready: bool = False
_pipeline_error: Optional[str] = None


def get_pipeline():
    """Return the loaded pipeline. Raises RuntimeError if not ready."""
    if not _pipeline_ready:
        raise RuntimeError(
            _pipeline_error or "Pipeline is not loaded yet. Server may still be starting."
        )
    return _pipeline


def is_pipeline_ready() -> bool:
    return _pipeline_ready


def get_pipeline_error() -> Optional[str]:
    return _pipeline_error


def _can_reach_huggingface() -> bool:
    """
    Check if HuggingFace is reachable AND the SSL environment is healthy.
    Returns False if SSL_CERT_FILE is set to a missing file (common issue).
    """
    import os
    import ssl

    # Check for broken SSL_CERT_FILE env var (common Windows issue)
    ssl_cert = os.environ.get("SSL_CERT_FILE", "")
    if ssl_cert and not Path(ssl_cert).exists():
        logger.warning(
            f"SSL_CERT_FILE is set but file does not exist: {ssl_cert}\n"
            f"  → Clearing it to fix SSL errors."
        )
        del os.environ["SSL_CERT_FILE"]

    # Also clear REQUESTS_CA_BUNDLE if broken
    ca_bundle = os.environ.get("REQUESTS_CA_BUNDLE", "")
    if ca_bundle and not Path(ca_bundle).exists():
        logger.warning(f"REQUESTS_CA_BUNDLE missing, clearing: {ca_bundle}")
        del os.environ["REQUESTS_CA_BUNDLE"]

    try:
        import urllib.request
        urllib.request.urlopen("https://huggingface.co", timeout=4)
        return True
    except Exception as e:
        logger.warning(f"HuggingFace not reachable: {e}")
        return False


def _init_controlnet_from_scratch(sd_unet_config_path: str, dtype) -> "ControlNetModel":  # noqa: F821
    """
    Initialize a ControlNetModel with random weights derived from the
    SD v1.5 UNet config. This allows running the pipeline WITHOUT downloading
    anything — useful for testing the server when no trained ControlNet exists.

    NOTE: With random weights the output will look like noise. This is
    expected until you train the ControlNet (Step 2 of the project).
    """
    from diffusers import ControlNetModel
    from diffusers.models.controlnet import ControlNetModel

    logger.info("Initializing ControlNet with random weights from SD UNet config...")
    logger.warning(
        "⚠  No trained ControlNet available — output will be random/noise.\n"
        "   Train the model first to get meaningful RGB outputs."
    )

    # SD v1.5 ControlNet standard config
    controlnet = ControlNetModel(
        in_channels=4,
        layers_per_block=2,
        block_out_channels=(320, 640, 1280, 1280),
        down_block_types=(
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "DownBlock2D",
        ),
        cross_attention_dim=768,
        conditioning_embedding_out_channels=(16, 32, 96, 256),
    )
    controlnet = controlnet.to(dtype=dtype)
    logger.info("ControlNet initialized with random weights ✔ (untrained)")
    return controlnet


def load_pipeline() -> None:
    """
    Load the full inference pipeline into GPU memory.

    Cascade of fallbacks:
      1. Use local trained ControlNet (checkpoints/controlnet/) — best quality
      2. Use HuggingFace ControlNet download (requires internet)
      3. Initialize fresh ControlNet with random weights (offline fallback)
    """
    global _pipeline, _pipeline_ready, _pipeline_error

    try:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

        from backend.config import (
            SD_MODEL_PATH,
            CONTROLNET_LOCAL_PATH,
            CONTROLNET_HF_FALLBACK,
            LORA_WEIGHTS_PATH,
            TORCH_DTYPE,
            USE_LORA,
        )

        # ── Diffusers imports ──────────────────────────────────────────────────
        from diffusers import (
            StableDiffusionControlNetPipeline,
            ControlNetModel,
            UniPCMultistepScheduler,
        )

        # ── Device & dtype ─────────────────────────────────────────────────────
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype  = torch.float16 if (TORCH_DTYPE == "fp16" and device == "cuda") else torch.float32

        logger.info(f"Device: {device} | Dtype: {dtype}")

        # ── Step 1: Load ControlNet (cascade fallback) ─────────────────────────
        controlnet = None

        # 1A — Local trained checkpoint
        controlnet_local = Path(CONTROLNET_LOCAL_PATH)
        has_local = (
            controlnet_local.exists()
            and any(controlnet_local.iterdir())
            and (
                any(controlnet_local.glob("*.safetensors"))
                or any(controlnet_local.glob("*.bin"))
                or (controlnet_local / "config.json").exists()
            )
        )

        if has_local:
            logger.info(f"Loading local trained ControlNet: {controlnet_local}")
            controlnet = ControlNetModel.from_pretrained(
                str(controlnet_local), torch_dtype=dtype
            )
            logger.info("Local ControlNet loaded [OK]")

        # 1B — HuggingFace download (only if internet reachable)
        if controlnet is None:
            logger.info("Checking internet connectivity...")
            if _can_reach_huggingface():
                logger.info(f"Internet OK — downloading ControlNet: {CONTROLNET_HF_FALLBACK}")
                try:
                    controlnet = ControlNetModel.from_pretrained(
                        CONTROLNET_HF_FALLBACK, torch_dtype=dtype
                    )
                    logger.info("HuggingFace ControlNet downloaded [OK]")
                except Exception as hf_err:
                    logger.warning(f"HuggingFace download failed: {hf_err}")
            else:
                logger.warning("No internet access detected.")

        # 1C — Offline fallback: fresh random ControlNet from SD UNet config
        if controlnet is None:
            logger.warning(
                "Falling back to randomly initialized ControlNet.\n"
                "  → Output will be noise until you train the model.\n"
                "  → Place trained weights in: checkpoints/controlnet/"
            )
            controlnet = _init_controlnet_from_scratch(
                str(Path(SD_MODEL_PATH) / "unet" / "config.json"),
                dtype
            )

        # ── Step 2: Load SD v1.5 pipeline ─────────────────────────────────────
        sd_local = Path(SD_MODEL_PATH)

        # Check for actual weight files — git clone only downloads config.json,
        # not the large .safetensors/.bin weight files (Git LFS)
        def _has_weights(folder: Path) -> bool:
            """Return True if a subfolder contains actual model weight files."""
            if not folder.exists():
                return False
            weight_files = (
                list(folder.glob("*.safetensors")) +
                list(folder.glob("*.bin")) +
                list(folder.glob("*.ckpt"))
            )
            return len(weight_files) > 0

        has_local_sd = (
            sd_local.exists()
            and (sd_local / "model_index.json").exists()
            and _has_weights(sd_local / "unet")
            and _has_weights(sd_local / "text_encoder")
            and _has_weights(sd_local / "vae")
        )

        if has_local_sd:
            sd_path   = str(sd_local)
            sd_source = "local"
            logger.info(f"Loading local SD v1.5: {sd_path}")
        else:
            sd_path   = "runwayml/stable-diffusion-v1-5"
            sd_source = "HuggingFace (weights not found locally)"
            logger.warning(
                f"Local SD weights not found in: {sd_local}\n"
                f"  (Only config.json found — model was git-cloned without Git LFS)\n"
                f"  Falling back to HuggingFace download: {sd_path}"
            )

        pipeline = StableDiffusionControlNetPipeline.from_pretrained(
            sd_path,
            controlnet=controlnet,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )
        logger.info(f"SD v1.5 pipeline loaded [{sd_source}] [OK]")

        # ── Step 3: Apply LoRA if available ───────────────────────────────────
        lora_path  = Path(LORA_WEIGHTS_PATH)
        # Check for PEFT-format adapter (saved by train.py using save_pretrained)
        has_adapter_config = (lora_path / "adapter_config.json").exists()
        lora_files = list(lora_path.glob("*.safetensors")) + list(lora_path.glob("*.bin"))

        if not USE_LORA:
            logger.info(
                "LoRA disabled (config.USE_LORA=False) — trained ControlNet only. "
                "The current adapter degrades output; see backend/config.py."
            )
        elif has_adapter_config and lora_files:
            logger.info(f"Applying PEFT LoRA adapter from: {lora_path}")
            # train.py saves via PeftModel.save_pretrained, whose keys are prefixed
            # base_model.model.* — diffusers' load_lora_weights cannot parse those,
            # so the PEFT loader below is the path that actually succeeds here.
            try:
                pipeline.load_lora_weights(str(lora_path), adapter_name="thermal_lora")
                pipeline.set_adapters(["thermal_lora"])
                logger.info("LoRA adapter applied via diffusers [OK]")
            except Exception as e1:
                logger.warning(f"Diffusers LoRA load failed ({e1}), trying PEFT direct load...")
                try:
                    from peft import PeftModel
                    pipeline.unet = PeftModel.from_pretrained(
                        pipeline.unet, str(lora_path), adapter_name="thermal_lora"
                    )
                    pipeline.unet = pipeline.unet.merge_and_unload()
                    logger.info("LoRA applied via PEFT merge_and_unload [OK]")
                except Exception as e2:
                    logger.warning(
                        f"LoRA load skipped — both methods failed.\n"
                        f"  Diffusers: {e1}\n"
                        f"  PEFT:      {e2}\n"
                        f"  Running base model without LoRA."
                    )
        elif lora_files:
            # Legacy: plain .safetensors without adapter_config.json
            logger.info(f"Applying LoRA weights (legacy format) from: {lora_path}")
            try:
                pipeline.load_lora_weights(str(lora_path))
                logger.info("LoRA applied (legacy) [OK]")
            except Exception as e:
                logger.warning(f"LoRA load failed (skipping): {e}")
        else:
            logger.info("No LoRA weights found — base model only (train first).")

        # ── Step 4: Scheduler ─────────────────────────────────────────────────
        pipeline.scheduler = UniPCMultistepScheduler.from_config(
            pipeline.scheduler.config
        )
        logger.info("Scheduler: UniPCMultistep [OK]")

        # ── Step 5 & 6: Move to device FIRST, then apply optimizations ────────
        # IMPORTANT: Must call .to(device) BEFORE any memory optimization APIs.
        # enable_sequential_cpu_offload() conflicts with .to(device) — removed.
        pipeline = pipeline.to(device)
        logger.info(f"Pipeline -> {device} (fp16) [OK]")

        # xFormers: memory-efficient attention (saves ~30% VRAM)
        try:
            pipeline.enable_xformers_memory_efficient_attention()
            logger.info("xFormers memory-efficient attention [OK]")
        except Exception:
            logger.info("xFormers unavailable -- using standard attention.")

        # Attention slicing for 6 GB VRAM (RTX 3050)
        if device == "cuda":
            try:
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                logger.info(f"GPU VRAM: {vram_gb:.1f} GB")
                pipeline.enable_attention_slicing(1)
                logger.info("Attention slicing enabled [OK]")
            except Exception as e:
                logger.warning(f"VRAM optimization failed: {e}")

        _pipeline       = pipeline
        _pipeline_ready = True

        logger.info("=" * 60)
        logger.info("  AI Pipeline READY — Accepting inference requests!")
        logger.info("=" * 60)

    except Exception as e:
        _pipeline_error = str(e)
        _pipeline_ready = False
        logger.error(f"Pipeline load FAILED: {e}", exc_info=True)
        raise
