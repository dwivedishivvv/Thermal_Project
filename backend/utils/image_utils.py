# =============================================================================
# backend/utils/image_utils.py
# Image preprocessing and postprocessing utilities.
# =============================================================================

import io
import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)


def load_image_from_bytes(data: bytes) -> Image.Image:
    """
    Load a PIL Image from raw bytes (from uploaded file).
    Converts to RGB regardless of original mode (grayscale, RGBA, etc.).
    """
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)   # fix phone rotation
        img = img.convert("RGB")
        return img
    except Exception as e:
        raise ValueError(f"Cannot decode image: {e}") from e


def preprocess_for_controlnet(image: Image.Image, size: int = 512) -> Image.Image:
    """
    Prepare a thermal IR image as ControlNet conditioning input.

    Steps:
      1. Resize to model resolution (square crop from center)
      2. Normalize to [0, 255] RGB
      3. Keep as PIL Image (diffusers handles tensor conversion internally)

    Args:
        image: Raw thermal image (PIL, RGB)
        size:  Target resolution (default 512 for SD v1.5)

    Returns:
        Preprocessed PIL Image ready for ControlNet
    """
    # ── Resize with aspect-ratio-preserving center crop ──────────────────────
    img = resize_and_crop(image, size)

    # ── Ensure RGB ────────────────────────────────────────────────────────────
    img = img.convert("RGB")

    logger.debug(f"Preprocessed image: {img.size}, mode: {img.mode}")
    return img


def resize_and_crop(image: Image.Image, target_size: int) -> Image.Image:
    """
    Resize image so the shorter side = target_size, then center crop.
    This preserves aspect ratio and avoids distortion.
    """
    w, h = image.size
    if w < h:
        new_w = target_size
        new_h = int(h * target_size / w)
    else:
        new_h = target_size
        new_w = int(w * target_size / h)

    image = image.resize((new_w, new_h), Image.LANCZOS)

    # Center crop
    left   = (new_w - target_size) // 2
    top    = (new_h - target_size) // 2
    right  = left + target_size
    bottom = top  + target_size
    image  = image.crop((left, top, right, bottom))
    return image


def postprocess_output(image: Image.Image) -> Image.Image:
    """
    Postprocess the generated RGB image.
    Currently a pass-through; add custom adjustments here if needed.
    (e.g., sharpening, color correction, denoising)
    """
    return image


def image_to_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    """Convert PIL Image to bytes for HTTP response."""
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    buffer.seek(0)
    return buffer.getvalue()


def save_image(image: Image.Image, output_dir: Path, filename: str) -> Path:
    """Save image to disk and return the saved path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    image.save(str(path))
    logger.info(f"Saved output image: {path}")
    return path


def validate_image_file(content_type: str, file_size: int, max_mb: int = 50) -> None:
    """
    Validate uploaded file type and size.
    Raises ValueError if invalid.
    """
    from backend.config import ALLOWED_EXTENSIONS
    if content_type not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {content_type}. "
            f"Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    max_bytes = max_mb * 1024 * 1024
    if file_size > max_bytes:
        raise ValueError(f"File too large: {file_size / 1e6:.1f} MB. Max: {max_mb} MB.")
