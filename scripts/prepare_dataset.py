"""
prepare_dataset.py -- Step 2: Build the Dataset Index
======================================================
Processes raw Cars + Flowers image pairs into a training-ready manifest.

What it does:
  1. Finds all matched grey/colour pairs by filename stem (perfect 1-to-1)
  2. Converts channels correctly:
       Conditioning (grey):  RGBA -> L -> RGB   (true 3-ch greyscale for ControlNet)
       Target (colour):      RGBA -> RGB         (strip alpha only)
  3. Center-crops to square, then resizes to 512x512 with LANCZOS (high quality).
       Same spatial transform applied to BOTH images in a pair so they stay aligned.
  4. Saves processed images to dataset/processed/{Cars,Flowers}/{conditioning,target}/
  5. Writes dataset/dataset_manifest.jsonl  -- one JSON line per pair.
  6. 90/10 train/val split, stratified by class.
  7. Saves dataset/preview_upscaled_flowers.png  -- a grid of N upscaled flower
       pairs (grey + colour side-by-side) so you can check edge quality before
       committing to training.

NOTE: Flowers are 128x128 and will be upscaled 4x to 512x512.
      The preview grid lets you visually confirm edges are sharp enough for
      canny detection before training starts.

To adapt for the thermal dataset later: just change CLASSES to point at your
thermal conditioning folder and thermal-to-RGB target folder. Everything else
stays the same.
"""

import json
import random
import sys
from pathlib import Path

try:
    from PIL import Image
    import numpy as np
except ImportError:
    print("ERROR: Pillow and numpy are required. Run:  pip install Pillow numpy")
    sys.exit(1)

# =============================================================================
# Paths (all relative to project root, resolved from this script's location)
# =============================================================================
PROJECT_ROOT  = Path(__file__).resolve().parent.parent
DATA_ROOT     = PROJECT_ROOT / "dataset" / "data"
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
MANIFEST_PATH = PROJECT_ROOT / "dataset" / "dataset_manifest.jsonl"
PREVIEW_PATH  = PROJECT_ROOT / "dataset" / "preview_upscaled_flowers.png"

# =============================================================================
# Settings
# =============================================================================
RESOLUTION  = 512     # SD v1.5 native resolution
VAL_RATIO   = 0.10    # 10% of each class held out for validation
RANDOM_SEED = 42
PREVIEW_N   = 4       # how many flower pairs to show in the upscaling preview

# =============================================================================
# Class configuration
# Swap grey_dir / colour_dir here when moving to the thermal dataset.
# =============================================================================
CLASSES = {
    "Cars": {
        "grey_dir":   DATA_ROOT / "Cars" / "cars_grey",
        "colour_dir": DATA_ROOT / "Cars" / "cars_colour",
        "ext":        ".bmp",
        "caption":    "a photo of a car, natural colors, photorealistic",
    },
    "Flowers": {
        "grey_dir":   DATA_ROOT / "Flowers" / "flowers_grey",
        "colour_dir": DATA_ROOT / "Flowers" / "flowers_colour",
        "ext":        ".png",
        "caption":    "a photo of a flower, natural colors, photorealistic",
    },
}


# =============================================================================
# Image processing helpers
# =============================================================================

def center_crop_and_resize(img: Image.Image, size: int) -> Image.Image:
    """
    1. Center-crop to square (no distortion).
    2. Resize to (size, size) with LANCZOS (best quality downscale AND upscale).

    Called identically on both conditioning and target images so they remain
    pixel-aligned after the transform.
    """
    w, h  = img.size
    short = min(w, h)
    left  = (w - short) // 2
    top   = (h - short) // 2
    img   = img.crop((left, top, left + short, top + short))
    img   = img.resize((size, size), Image.LANCZOS)
    return img


def process_conditioning(img: Image.Image) -> Image.Image:
    """
    Convert a raw grey image (may be RGBA/RGB/L) to a proper 3-channel greyscale.

    Steps:
      img.convert("L")   -> collapse all channels to true luminance (single ch)
      .convert("RGB")    -> replicate back to 3 identical channels

    ControlNet requires 3-channel (H,W,3) input -- passing a real grey image
    (all three channels equal) is correct and what the canny ControlNet expects.
    """
    return img.convert("L").convert("RGB")


def process_target(img: Image.Image) -> Image.Image:
    """
    Convert a raw colour image (may be RGBA) to plain RGB by stripping the
    alpha channel. No greyscale conversion -- we want full colour here.
    """
    return img.convert("RGB")


# =============================================================================
# Preview grid
# =============================================================================

def save_preview_grid(samples: list, out_path: Path) -> None:
    """
    Build and save a visual inspection grid for upscaled flowers.

    Layout  (rows x cols):
      Row 0:  N conditioning images (grey->RGB, upscaled to 512x512)
      Row 1:  N target images       (colour,    upscaled to 512x512)

    Shown at half-resolution (256px) so the grid fits on screen.

    Args:
        samples:  list of (cond_img, tgt_img) PIL images at RESOLUTION px
        out_path: where to save the PNG
    """
    cell  = 256   # display size per cell
    pad   = 6
    n     = len(samples)
    rows  = 2     # conditioning row + colour row
    row_labels = ["Conditioning (grey->RGB)", "Target (colour)"]

    label_h = 28
    grid_w  = n * (cell + pad) + pad
    grid_h  = rows * (cell + pad) + pad + label_h

    grid = Image.new("RGB", (grid_w, grid_h), color=(25, 25, 25))

    for row_i in range(rows):
        for col_i, (cond_img, tgt_img) in enumerate(samples):
            img = cond_img if row_i == 0 else tgt_img
            thumb = img.resize((cell, cell), Image.LANCZOS)
            x = pad + col_i * (cell + pad)
            y = label_h + pad + row_i * (cell + pad)
            grid.paste(thumb, (x, y))

    grid.save(out_path)
    print(f"  [Preview] Saved upscaled flower grid -> {out_path}")
    print(f"            Open this image to check edge sharpness before training.")


# =============================================================================
# Core processing
# =============================================================================

def build_pairs(grey_dir: Path, colour_dir: Path, ext: str) -> list:
    """
    Find all file pairs matched by filename stem.
    Returns sorted list of stem strings.
    """
    grey_stems   = {p.stem for p in grey_dir.glob(f"*{ext}")}
    colour_stems = {p.stem for p in colour_dir.glob(f"*{ext}")}
    matched = sorted(grey_stems & colour_stems)
    only_grey   = grey_stems - colour_stems
    only_colour = colour_stems - grey_stems
    if only_grey or only_colour:
        print(f"  WARNING: {len(only_grey)} grey-only, {len(only_colour)} colour-only files -- these pairs are skipped.")
    return matched


def process_class(cls_name: str, cfg: dict) -> list:
    """
    Process all image pairs for one class.
    Returns list of raw manifest entry dicts (no split field yet).
    """
    print(f"\n  [{cls_name}]")
    grey_dir   = cfg["grey_dir"]
    colour_dir = cfg["colour_dir"]
    ext        = cfg["ext"]

    # Output directories
    cond_out = PROCESSED_DIR / cls_name / "conditioning"
    tgt_out  = PROCESSED_DIR / cls_name / "target"
    cond_out.mkdir(parents=True, exist_ok=True)
    tgt_out.mkdir(parents=True, exist_ok=True)

    stems = build_pairs(grey_dir, colour_dir, ext)
    print(f"    {len(stems)} matched pairs | source size: ", end="")
    # Print source size from first image
    sample = Image.open(grey_dir / f"{stems[0]}{ext}")
    print(f"{sample.size[0]}x{sample.size[1]} {sample.mode} -> 512x512 RGB")

    manifest_entries = []
    preview_samples  = []   # Collected only for Flowers

    for i, stem in enumerate(stems):
        raw_grey   = Image.open(grey_dir   / f"{stem}{ext}")
        raw_colour = Image.open(colour_dir / f"{stem}{ext}")

        # Convert channel modes
        cond_img = process_conditioning(raw_grey)
        tgt_img  = process_target(raw_colour)

        # Apply identical spatial transform (same crop window, same LANCZOS resize)
        cond_img = center_crop_and_resize(cond_img, RESOLUTION)
        tgt_img  = center_crop_and_resize(tgt_img,  RESOLUTION)

        # Save processed images as PNG (lossless)
        cond_save = cond_out / f"{stem}.png"
        tgt_save  = tgt_out  / f"{stem}.png"
        cond_img.save(cond_save)
        tgt_img.save(tgt_save)

        manifest_entries.append({
            "conditioning_image": str(cond_save),
            "image":              str(tgt_save),
            "caption":            cfg["caption"],
            "class":              cls_name,
            "stem":               stem,
        })

        # Collect preview samples (Flowers only -- the ones that need heavy upscaling)
        if cls_name == "Flowers" and len(preview_samples) < PREVIEW_N:
            preview_samples.append((cond_img.copy(), tgt_img.copy()))

        if (i + 1) % 50 == 0 or (i + 1) == len(stems):
            print(f"    Processed {i+1}/{len(stems)}")

    # Save preview grid for Flowers so user can check upscaling quality
    if cls_name == "Flowers" and preview_samples:
        save_preview_grid(preview_samples, PREVIEW_PATH)

    return manifest_entries


def split_manifest(entries: list, val_ratio: float, seed: int) -> list:
    """
    Stratified train/val split.
    Groups entries by class, shuffles each group independently, assigns split labels.
    """
    rng = random.Random(seed)

    by_class = {}
    for e in entries:
        by_class.setdefault(e["class"], []).append(e)

    result = []
    for cls_name, cls_entries in sorted(by_class.items()):
        shuffled = cls_entries[:]
        rng.shuffle(shuffled)
        n_val   = max(1, int(len(shuffled) * val_ratio))
        n_train = len(shuffled) - n_val
        for idx, e in enumerate(shuffled):
            e["split"] = "val" if idx < n_val else "train"
        result.extend(shuffled)
        print(f"    {cls_name}: {n_train} train | {n_val} val")

    return result


# =============================================================================
# Entry point
# =============================================================================

def main():
    print("\n" + "=" * 60)
    print("  PREPARE DATASET -- Step 2")
    print("=" * 60)
    print(f"  Output root : {PROCESSED_DIR}")
    print(f"  Manifest    : {MANIFEST_PATH}")
    print(f"  Resolution  : {RESOLUTION}x{RESOLUTION}")

    all_entries = []
    for cls_name, cfg in CLASSES.items():
        entries = process_class(cls_name, cfg)
        all_entries.extend(entries)

    print(f"\n  Splitting {len(all_entries)} total entries ({VAL_RATIO*100:.0f}% val)...")
    all_entries = split_manifest(all_entries, VAL_RATIO, RANDOM_SEED)

    # Write manifest
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        for entry in all_entries:
            f.write(json.dumps(entry) + "\n")

    n_train = sum(1 for e in all_entries if e["split"] == "train")
    n_val   = sum(1 for e in all_entries if e["split"] == "val")

    print(f"\n  Manifest written: {MANIFEST_PATH}")
    print(f"  Total: {len(all_entries)} | Train: {n_train} | Val: {n_val}")
    print(f"\n  ACTION REQUIRED: Open the preview image and check flower upscaling quality.")
    print(f"  Preview: {PREVIEW_PATH}")
    print("\n  Dataset preparation complete.\n")


if __name__ == "__main__":
    main()
