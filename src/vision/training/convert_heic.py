#!/usr/bin/env python3
"""
Batch HEIC to JPEG Converter for Surgical Instrument Training Data.

Converts Apple iPhone HEIC photos into normalized, high-quality JPEGs.
Applies EXIF orientation normalization (exif_transpose) and optional
downsampling to standard training resolutions.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    HAS_HEIF = True
except ImportError:
    HAS_HEIF = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [HEIC-Convert] %(message)s",
)
logger = logging.getLogger("convert_heic")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "vision" / "scapels"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "vision" / "scalpel_jpg"


def convert_heic_image(
    input_path: Path,
    output_path: Path,
    max_dim: int = 1920,
    quality: int = 95,
) -> Tuple[bool, str]:
    """
    Converts a single HEIC file to JPEG with EXIF orientation correction.

    Args:
        input_path: Path to source .heic file.
        output_path: Target path for .jpg file.
        max_dim: Maximum width or height; scales down if larger while keeping aspect ratio.
        quality: JPEG compression quality (1-100).

    Returns:
        (success: bool, message: str)
    """
    try:
        with Image.open(input_path) as img:
            # Correct orientation from camera metadata (portrait vs landscape)
            img = ImageOps.exif_transpose(img)

            # Ensure RGB color mode (discard any unusual alpha channels for JPEG)
            if img.mode != "RGB":
                img = img.convert("RGB")

            # Scale down if exceeds max_dim to keep training fast and memory efficient
            w, h = img.size
            if max(w, h) > max_dim:
                scale = max_dim / float(max(w, h))
                new_w = int(w * scale)
                new_h = int(h * scale)
                img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

            output_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(output_path, "JPEG", quality=quality, optimize=True)

        return True, f"{output_path.name} ({img.size[0]}x{img.size[1]})"
    except Exception as e:
        return False, f"Failed {input_path.name}: {e}"


def convert_batch(
    input_dir: Path,
    output_dir: Path,
    max_dim: int = 1920,
    quality: int = 95,
) -> List[Path]:
    """
    Converts all .heic / .HEIC files in input_dir and saves to output_dir.
    """
    if not HAS_HEIF:
        raise ImportError(
            "pillow-heif is required to convert HEIC images. "
            "Install it using: pip install pillow-heif"
        )

    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    heic_files = sorted(
        [p for p in input_dir.iterdir() if p.suffix.lower() == ".heic" and p.is_file()]
    )

    if not heic_files:
        logger.warning("No .heic files found in: %s", input_dir)
        return []

    logger.info("Found %d HEIC images in: %s", len(heic_files), input_dir)
    logger.info("Destination directory: %s (max_dim=%d, quality=%d)", output_dir, max_dim, quality)

    converted: List[Path] = []
    for idx, heic_path in enumerate(heic_files, 1):
        target_jpg = output_dir / f"{heic_path.stem}.jpg"
        ok, msg = convert_heic_image(heic_path, target_jpg, max_dim=max_dim, quality=quality)
        if ok:
            converted.append(target_jpg)
            if idx % 20 == 0 or idx == len(heic_files):
                logger.info("[%d/%d] Converted %s", idx, len(heic_files), msg)
        else:
            logger.error("[%d/%d] %s", idx, len(heic_files), msg)

    logger.info("Batch conversion complete: %d/%d successfully saved to %s",
                len(converted), len(heic_files), output_dir)
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert HEIC images to JPEG for training")
    parser.add_argument("--input", "-i", type=Path, default=DEFAULT_INPUT_DIR,
                        help=f"Input folder containing .heic files (default: {DEFAULT_INPUT_DIR})")
    parser.add_argument("--output", "-o", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help=f"Output folder for .jpg files (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--max-dim", type=int, default=1920,
                        help="Max width or height in pixels (default: 1920)")
    parser.add_argument("--quality", type=int, default=95,
                        help="JPEG quality 1-100 (default: 95)")
    args = parser.parse_args()

    convert_batch(args.input, args.output, max_dim=args.max_dim, quality=args.quality)


if __name__ == "__main__":
    main()
