"""
prepare_hd_desert_dataset.py -- builds a standalone training manifest for the
HD desert fine-tune: continuing training of the existing ControlNet + LoRA
checkpoint on the new 144 HD Color / Grey_scale pairs.

Reads paired images from dataset/HD_desert_images/{Color,Grey_scale}/
(already matched 1:1 by filename via prepare_paired_dataset.py), derives a
caption per image from its own color/brightness statistics (same heuristic
as prepare_controlnet_dataset.py -- no captioning model is wired into this
project), resizes each pair to 512x512, and writes:

  dataset/processed/HD_Desert/{conditioning,target}/*.png
  dataset/hd_desert_manifest.jsonl   -- {conditioning_image,image,caption,
                                          class,stem,split} schema that
                                          scripts/train.py reads via --manifest.

Kept separate from dataset/dataset_manifest.jsonl on purpose: this fine-tune
phase trains on ONLY the 144 new HD pairs, not remixed with Cars/Flowers/Desert.

Usage:
    python scripts/prepare_hd_desert_dataset.py
"""

import json
import os
import random

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = 500_000_000  # these are large stock photos (see prepare_paired_dataset.py)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE         = os.path.join(PROJECT_ROOT, "dataset", "HD_desert_images")
COLOR_DIR    = os.path.join(BASE, "Color")
GREY_DIR     = os.path.join(BASE, "Grey_scale")

PROCESSED_DIR = os.path.join(PROJECT_ROOT, "dataset", "processed", "HD_Desert")
MANIFEST_PATH = os.path.join(PROJECT_ROOT, "dataset", "hd_desert_manifest.jsonl")

RESOLUTION   = 512
VAL_FRACTION = 0.10
SPLIT_SEED   = 42


# =============================================================================
# Heuristic per-image captioning (identical approach to prepare_controlnet_dataset.py)
# =============================================================================

def _is_warm_hue(h: float) -> bool:
    """PIL HSV hue is 0-255; warm band covers red/orange/yellow (~0-45deg, ~330-360deg)."""
    return h < 32 or h > 233


def analyze_desert_image(img: Image.Image) -> dict:
    """
    Reads sky (top 40%) and ground (bottom 60%) regions of a desert photo and
    buckets them into sky_condition / lighting / sand_color from mean hue,
    saturation and brightness -- a cheap stand-in for a real captioning model.
    """
    small = img.convert("RGB").resize((128, 128), Image.BILINEAR)
    hsv   = np.array(small.convert("HSV"), dtype=np.float32)

    split_row      = hsv.shape[0] * 2 // 5
    sky, ground    = hsv[:split_row], hsv[split_row:]
    sky_h, sky_s, sky_v = sky[..., 0].mean(), sky[..., 1].mean(), sky[..., 2].mean()
    gnd_h, gnd_s, gnd_v = ground[..., 0].mean(), ground[..., 1].mean(), ground[..., 2].mean()
    overall_v, overall_s = hsv[..., 2].mean(), hsv[..., 1].mean()

    if _is_warm_hue(sky_h) and sky_v < 170:
        sky_condition = "dusk" if sky_v < 110 else "dawn"
    elif sky_s < 30 and sky_v > 150:
        sky_condition = "clear"
    elif sky_s < 45 and sky_v < 150:
        sky_condition = "overcast"
    elif sky_s < 65:
        sky_condition = "hazy"
    else:
        sky_condition = "clear"

    if overall_v > 200 and overall_s < 60:
        lighting = "harsh midday"
    elif _is_warm_hue(gnd_h) and 90 <= overall_v <= 190 and gnd_s > 60:
        lighting = "golden hour"
    elif overall_v < 90:
        lighting = "blue hour"
    else:
        lighting = "soft diffuse"

    if gnd_h < 12 or gnd_h > 245:
        sand_color = "red"
    elif gnd_s < 40 and gnd_v > 170:
        sand_color = "pale"
    elif gnd_v < 130:
        sand_color = "ochre"
    else:
        sand_color = "golden"

    return {"sky_condition": sky_condition, "lighting": lighting, "sand_color": sand_color}


def build_caption(analysis: dict) -> str:
    return (
        f"a color photo of a desert landscape, {analysis['sand_color']} sand dunes, "
        f"{analysis['sky_condition']} sky, {analysis['lighting']} lighting, photorealistic"
    )


def _make_portable(path_str: str) -> str:
    """
    Rewrite an absolute path that lives under PROJECT_ROOT into a relative,
    forward-slash path, so the manifest works on any machine (e.g. Colab)
    once dataset/processed/ is copied alongside it.
    """
    try:
        rel = os.path.relpath(path_str, PROJECT_ROOT)
    except ValueError:
        return path_str
    if rel.startswith(".."):
        return path_str
    return rel.replace(os.sep, "/")


# =============================================================================
# Main
# =============================================================================

def main():
    if not os.path.exists(COLOR_DIR):
        print(f"Error: {COLOR_DIR} not found.")
        return
    if not os.path.exists(GREY_DIR):
        print(f"Error: {GREY_DIR} not found.")
        return

    image_files = sorted(
        f for f in os.listdir(COLOR_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )
    image_files = [f for f in image_files if os.path.exists(os.path.join(GREY_DIR, f))]
    print(f"Found {len(image_files)} HD desert pairs with matching color + grayscale images.")
    if not image_files:
        return

    cond_out_dir = os.path.join(PROCESSED_DIR, "conditioning")
    tgt_out_dir  = os.path.join(PROCESSED_DIR, "target")
    os.makedirs(cond_out_dir, exist_ok=True)
    os.makedirs(tgt_out_dir, exist_ok=True)

    # Reproducible 90/10 train/val split
    shuffled = image_files[:]
    random.Random(SPLIT_SEED).shuffle(shuffled)
    n_val   = max(1, round(len(shuffled) * VAL_FRACTION))
    val_set = set(shuffled[:n_val])

    manifest_entries = []

    for i, filename in enumerate(image_files, 1):
        stem       = os.path.splitext(filename)[0]
        color_path = os.path.join(COLOR_DIR, filename)
        grey_path  = os.path.join(GREY_DIR, filename)

        color_img = Image.open(color_path).convert("RGB")
        grey_img  = Image.open(grey_path).convert("RGB")  # 3-ch grayscale; ControlNet expects RGB-order input

        caption = build_caption(analyze_desert_image(color_img))

        cond_out = os.path.join(cond_out_dir, f"{stem}.png")
        tgt_out  = os.path.join(tgt_out_dir, f"{stem}.png")
        grey_img.resize((RESOLUTION, RESOLUTION), Image.LANCZOS).save(cond_out)
        color_img.resize((RESOLUTION, RESOLUTION), Image.LANCZOS).save(tgt_out)

        split = "val" if filename in val_set else "train"

        manifest_entries.append({
            "conditioning_image": _make_portable(cond_out),
            "image":              _make_portable(tgt_out),
            "caption":            caption,
            "class":              "HD_Desert",
            "stem":               stem,
            "split":              split,
        })

        if i % 25 == 0 or i == len(image_files):
            print(f"  Processed {i}/{len(image_files)}")

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        for e in manifest_entries:
            f.write(json.dumps(e) + "\n")

    n_train = sum(1 for e in manifest_entries if e["split"] == "train")
    n_val_actual = len(manifest_entries) - n_train
    print(f"\nWrote {len(manifest_entries)} entries ({n_train} train / {n_val_actual} val) -> {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
