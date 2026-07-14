"""
inspect_dataset.py
==================
Step 1 inspection script — run BEFORE writing any training code.
Verifies:
  - Exact folder tree
  - Pairing completeness (grey <-> colour by filename stem)
  - Image mode (L vs RGB) and resolution for a sample of each folder
  - Whether "greyscale" files are true 1-channel or 3-channel with equal channels
"""

import os
import sys
from pathlib import Path
from collections import defaultdict

try:
    from PIL import Image
except ImportError:
    print("ERROR: Pillow not installed. Run: pip install Pillow")
    sys.exit(1)

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT    = PROJECT_ROOT / "dataset" / "data"

CLASSES = {
    "Cars": {
        "grey":   DATA_ROOT / "Cars" / "cars_grey",
        "colour": DATA_ROOT / "Cars" / "cars_colour",
        "ext_grey":   ".bmp",
        "ext_colour": ".bmp",
    },
    "Flowers": {
        "grey":   DATA_ROOT / "Flowers" / "flowers_grey",
        "colour": DATA_ROOT / "Flowers" / "flowers_colour",
        "ext_grey":   ".png",
        "ext_colour": ".png",
    },
}

SAMPLE_N = 5   # how many images to inspect per folder


def inspect_image(path: Path) -> dict:
    """Return mode, size, and whether all channels are equal (pseudo-grey check)."""
    img = Image.open(path)
    info = {
        "mode":   img.mode,
        "size":   img.size,   # (W, H)
        "path":   str(path.name),
    }
    if img.mode == "RGB":
        import numpy as np
        arr = np.array(img)
        info["channels_equal"] = bool(
            (arr[:, :, 0] == arr[:, :, 1]).all() and
            (arr[:, :, 1] == arr[:, :, 2]).all()
        )
    else:
        info["channels_equal"] = None  # N/A for true L or other modes
    return info


def check_class(name: str, cfg: dict):
    grey_dir   = cfg["grey"]
    colour_dir = cfg["colour"]
    ext_g      = cfg["ext_grey"]
    ext_c      = cfg["ext_colour"]

    print(f"\n{'='*60}")
    print(f"  CLASS: {name}")
    print(f"  Grey   folder : {grey_dir}")
    print(f"  Colour folder : {colour_dir}")
    print(f"{'='*60}")

    # ── Collect stems ─────────────────────────────────────────────────────────
    grey_stems   = {p.stem for p in grey_dir.glob(f"*{ext_g}")}
    colour_stems = {p.stem for p in colour_dir.glob(f"*{ext_c}")}

    print(f"\n  File counts:")
    print(f"    Grey   : {len(grey_stems)} files  (ext={ext_g})")
    print(f"    Colour : {len(colour_stems)} files  (ext={ext_c})")

    only_grey   = grey_stems - colour_stems
    only_colour = colour_stems - grey_stems
    matched     = grey_stems & colour_stems

    print(f"\n  Pairing analysis:")
    print(f"    Matched pairs        : {len(matched)}")
    print(f"    Grey-only (no colour): {len(only_grey)}")
    print(f"    Colour-only (no grey): {len(only_colour)}")
    if only_grey:
        print(f"    → Missing colour for: {sorted(only_grey)[:10]}")
    if only_colour:
        print(f"    → Missing grey for  : {sorted(only_colour)[:10]}")

    # ── Sample inspection ─────────────────────────────────────────────────────
    sample_stems = sorted(matched)[:SAMPLE_N]

    print(f"\n  Sample image properties (first {SAMPLE_N} pairs):")
    print(f"  {'Stem':<20} {'G-mode':<8} {'G-size':<14} {'G-3ch-equal':<14} {'C-mode':<8} {'C-size':<14}")
    print(f"  {'-'*20} {'-'*8} {'-'*14} {'-'*14} {'-'*8} {'-'*14}")

    for stem in sample_stems:
        gpath = grey_dir   / f"{stem}{ext_g}"
        cpath = colour_dir / f"{stem}{ext_c}"
        gi = inspect_image(gpath)
        ci = inspect_image(cpath)
        equal_str = str(gi.get("channels_equal", "N/A"))
        print(f"  {stem:<20} {gi['mode']:<8} {str(gi['size']):<14} {equal_str:<14} {ci['mode']:<8} {str(ci['size']):<14}")

    return {
        "matched": len(matched),
        "only_grey": len(only_grey),
        "only_colour": len(only_colour),
        "matched_stems": sorted(matched),
    }


def main():
    print("\n" + "="*60)
    print("  DATASET INSPECTION REPORT")
    print("="*60)
    print(f"  DATA_ROOT : {DATA_ROOT}")

    results = {}
    for cls_name, cfg in CLASSES.items():
        results[cls_name] = check_class(cls_name, cfg)

    print(f"\n\n{'='*60}")
    print("  SUMMARY")
    print(f"{'='*60}")
    total_pairs = sum(r["matched"] for r in results.values())
    print(f"  Total matched pairs  : {total_pairs}")
    for cls_name, r in results.items():
        print(f"  {cls_name:<12}: {r['matched']} pairs | "
              f"{r['only_grey']} grey-only | {r['only_colour']} colour-only")

    print("\n  ✔  Inspection complete. Review above before proceeding.\n")


if __name__ == "__main__":
    main()
