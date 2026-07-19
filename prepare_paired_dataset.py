#!/usr/bin/env python
# =============================================================================
# Paired Dataset Preparation  (color -> grayscale)
# -----------------------------------------------------------------------------
# 1. Renames every image in the Color folder to a zero-padded sequence
#    (0001.jpg, 0002.jpg, ...) while keeping each file's original extension.
# 2. Writes a grayscale twin of every image into the Grey_scale folder under
#    the exact same filename, so Color/0048.jpg <-> Grey_scale/0048.jpg.
#
# Nothing is resized, cropped or re-sampled: the grayscale image has the same
# pixel dimensions as its source. JPEG is re-encoded at quality=100 with
# subsampling disabled (a JPEG cannot be rewritten losslessly through a decode/
# encode cycle, but this is the highest-fidelity setting available); PNG and
# other lossless formats stay bit-exact in content.
#
# Usage:
#     python prepare_paired_dataset.py --dry-run     # preview, touch nothing
#     python prepare_paired_dataset.py               # rename + convert
#     python prepare_paired_dataset.py --dedupe      # drop byte-identical dupes
# =============================================================================

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

try:
    from PIL import Image, ImageFile, ImageOps
except ImportError:  # pragma: no cover
    sys.exit("Pillow is required:  pip install Pillow")

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = 500_000_000  # these are large stock photos

# =============================================================================
# Configuration
# =============================================================================

BASE = Path(r"D:\Thermal_Project\dataset\HD_desert_images")
COLOR_DIR = BASE / "Color"
GREY_DIR = BASE / "Grey_scale"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Formats whose encoder is lossless: content survives a decode/encode round trip.
LOSSLESS_FORMATS = {".png", ".bmp", ".tif", ".tiff"}

NAME_WIDTH = 4  # 0001 .. 9999


# =============================================================================
# Helpers
# =============================================================================


def file_digest(path: Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of the raw bytes, streamed so huge files stay off the heap."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def collect_images(directory: Path) -> list[Path]:
    """Every image file directly inside ``directory``, in stable sorted order."""
    return sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: p.name.lower(),
    )


def partition_duplicates(paths: list[Path]) -> tuple[list[Path], list[Path]]:
    """Split into (unique, duplicate) by content hash.

    Among identical files the tidier name wins: shorter first, then
    alphabetical. That keeps `foo.jpg` and discards `foo - Copy.jpg`, which
    plain sorted order would get backwards (space sorts before period).
    """
    seen: dict[str, Path] = {}
    unique: list[Path] = []
    duplicates: list[Path] = []

    for path in sorted(paths, key=lambda p: (len(p.name), p.name.lower())):
        digest = file_digest(path)
        if digest in seen:
            duplicates.append(path)
        else:
            seen[digest] = path
            unique.append(path)

    # Restore alphabetical order so the 0001..NNNN numbering stays deterministic
    # and independent of the preference ordering used for the tie-break above.
    key = lambda p: p.name.lower()
    return sorted(unique, key=key), sorted(duplicates, key=key)


# =============================================================================
# Task 1: sequential rename
# =============================================================================


def rename_sequentially(paths: list[Path], directory: Path, dry_run: bool) -> list[Path]:
    """Rename ``paths`` to 0001.ext, 0002.ext, ... inside ``directory``.

    Done in two passes via a temporary prefix. A direct rename would collide
    whenever a target name (say 0007.jpg) is still occupied by a source file
    that has not been processed yet, silently destroying it.
    """
    targets = [directory / f"{i:0{NAME_WIDTH}d}{p.suffix.lower()}" for i, p in enumerate(paths, 1)]

    if dry_run:
        for source, target in zip(paths, targets):
            print(f"  {source.name}  ->  {target.name}")
        return targets

    # Pass 1: park everything under a name that cannot clash with a final name.
    staged: list[Path] = []
    for index, source in enumerate(paths, 1):
        parked = directory / f".__staged_{index:0{NAME_WIDTH}d}{source.suffix.lower()}"
        source.rename(parked)
        staged.append(parked)

    # Pass 2: every final name is now guaranteed free.
    for parked, target in zip(staged, targets):
        parked.rename(target)

    return targets


# =============================================================================
# Task 2: grayscale generation
# =============================================================================


def save_grayscale(source: Path, destination: Path) -> tuple[int, int]:
    """Write a same-size grayscale copy of ``source``. Returns (width, height)."""
    with Image.open(source) as img:
        # Bake in the EXIF orientation flag, then carry the EXIF block over.
        # Without this a rotated source and its grayscale twin can disagree on
        # orientation, which silently breaks the pairing for training.
        img = ImageOps.exif_transpose(img)
        exif = img.info.get("exif")

        # "L" applies the ITU-R 601-2 luma transform. Per-pixel, no resampling,
        # so resolution and aspect ratio are untouched by construction.
        grey = img.convert("L")

        suffix = destination.suffix.lower()
        params: dict = {}

        if suffix in {".jpg", ".jpeg"}:
            params = {
                "format": "JPEG",
                "quality": 100,
                "subsampling": 0,  # no chroma decimation
                "optimize": True,  # smaller file, identical pixels
            }
        elif suffix == ".png":
            params = {"format": "PNG", "compress_level": 9}  # lossless at any level
        elif suffix == ".webp":
            params = {"format": "WEBP", "lossless": True, "quality": 100}
        elif suffix in {".tif", ".tiff"}:
            params = {"format": "TIFF", "compression": "tiff_lzw"}
        # .bmp and anything else fall through to Pillow's default for the suffix.

        if exif:
            params["exif"] = exif

        grey.save(destination, **params)
        return grey.size


def build_pairs(color_paths: list[Path], dry_run: bool) -> tuple[int, list[str]]:
    """Generate a grayscale twin for each path. Returns (written, failures)."""
    written = 0
    failures: list[str] = []

    for index, source in enumerate(color_paths, 1):
        destination = GREY_DIR / source.name
        if dry_run:
            print(f"  {source.name}  ->  Grey_scale/{destination.name}")
            written += 1
            continue

        try:
            width, height = save_grayscale(source, destination)
            written += 1
            print(f"  [{index:>4}/{len(color_paths)}] {source.name}  {width}x{height}")
        except Exception as exc:
            failures.append(f"{source.name}: {exc}")
            destination.unlink(missing_ok=True)
            print(f"  [{index:>4}/{len(color_paths)}] {source.name}  FAILED: {exc}")

    return written, failures


# =============================================================================
# Verification
# =============================================================================


def verify_pairs() -> None:
    """Confirm the two folders line up one-to-one and dimensions match."""
    color = {p.name for p in collect_images(COLOR_DIR)}
    grey = {p.name for p in collect_images(GREY_DIR)}

    print("\n--- verification ---")
    print(f"Color images      : {len(color)}")
    print(f"Grayscale images  : {len(grey)}")

    only_color = sorted(color - grey)
    only_grey = sorted(grey - color)

    if only_color:
        print(f"Missing grayscale : {len(only_color)}  e.g. {only_color[:5]}")
    if only_grey:
        print(f"Orphan grayscale  : {len(only_grey)}  e.g. {only_grey[:5]}")

    mismatched = []
    for name in sorted(color & grey):
        with Image.open(COLOR_DIR / name) as c, Image.open(GREY_DIR / name) as g:
            c_size = ImageOps.exif_transpose(c).size
            if c_size != g.size:
                mismatched.append(f"{name}: color {c_size} vs grey {g.size}")

    if mismatched:
        print(f"Size mismatches   : {len(mismatched)}")
        for line in mismatched[:5]:
            print(f"    {line}")
    elif not only_color and not only_grey:
        print("All pairs matched, resolutions identical.")


# =============================================================================
# Entry point
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a paired color/grayscale dataset.")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="print what would happen without renaming or writing anything",
    )
    parser.add_argument(
        "--dedupe", action="store_true",
        help="move byte-identical duplicates aside before numbering",
    )
    parser.add_argument(
        "--duplicates-dir", type=Path, default=None,
        help="where --dedupe moves duplicates (default: <base>/_duplicates)",
    )
    parser.add_argument(
        "--skip-rename", action="store_true",
        help="only regenerate grayscale images; leave existing filenames alone",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not COLOR_DIR.is_dir():
        sys.exit(f"Color directory not found: {COLOR_DIR}")

    GREY_DIR.mkdir(parents=True, exist_ok=True)

    images = collect_images(COLOR_DIR)
    if not images:
        sys.exit(f"No images found in {COLOR_DIR}")

    print(f"Color folder : {COLOR_DIR}")
    print(f"Grey folder  : {GREY_DIR}")
    print(f"Found        : {len(images)} images")

    # -- optional dedupe ------------------------------------------------------
    if args.dedupe:
        print("\nHashing for duplicates...")
        images, duplicates = partition_duplicates(images)
        print(f"Unique: {len(images)}   Duplicates: {len(duplicates)}")

        if duplicates:
            dup_dir = args.duplicates_dir or (BASE / "_duplicates")
            if args.dry_run:
                print(f"  would move {len(duplicates)} duplicates to {dup_dir}")
            else:
                dup_dir.mkdir(parents=True, exist_ok=True)
                for path in duplicates:
                    shutil.move(str(path), str(dup_dir / path.name))
                print(f"  moved {len(duplicates)} duplicates to {dup_dir}")

    # -- Task 1: rename -------------------------------------------------------
    if args.skip_rename:
        renamed = images
        print("\n=== Task 1: rename SKIPPED ===")
    else:
        print(f"\n=== Task 1: renaming {len(images)} images ===")
        renamed = rename_sequentially(images, COLOR_DIR, args.dry_run)
        if not args.dry_run:
            print(f"Renamed to {renamed[0].name} .. {renamed[-1].name}")

    # -- Task 2: grayscale ----------------------------------------------------
    print(f"\n=== Task 2: generating {len(renamed)} grayscale images ===")
    written, failures = build_pairs(renamed, args.dry_run)

    # -- summary --------------------------------------------------------------
    print("\n" + "=" * 58)
    print(f"Pairs written : {written}")
    if failures:
        print(f"Failures      : {len(failures)}")
        for line in failures:
            print(f"    {line}")

    if not args.dry_run:
        verify_pairs()

    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(130)
