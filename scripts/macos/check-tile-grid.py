#!/usr/bin/env python3
"""Measure 128×128 diagonal black-rate jumps in PNGs with NumPy and Pillow."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

TILE = 128
DEFAULT_CROP = (0, 100, 1280, 748)


def parse_crop(value):
    try:
        left, top, right, bottom = map(int, value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected left,top,right,bottom") from error
    if not (0 <= left < right and 0 <= top < bottom):
        raise argparse.ArgumentTypeError("crop must have positive width and height and a nonnegative origin")
    return left, top, right, bottom


def analyze(path, crop, threshold):
    with Image.open(path) as source:
        if crop is None and source.size == (1280, 784):
            crop = DEFAULT_CROP
        if crop and (crop[2] > source.width or crop[3] > source.height):
            raise ValueError(f"{path}: crop {crop} exceeds image size {source.size}")
        image = source.convert("RGB")
        rgb = np.asarray(image.crop(crop) if crop else image)

    height, width, _ = rgb.shape
    max_rgb = rgb.max(axis=2)
    black = max_rgb == 0
    packed = (rgb[:, :, 0].astype(np.uint32) << 16) | (rgb[:, :, 1].astype(np.uint32) << 8) | rgb[:, :, 2]
    colors, counts = np.unique(packed, return_counts=True)
    dominant = counts.argmax()

    offsets = np.arange(TILE)
    diagonal = offsets[:, None] - offsets[None, :]
    bands = [
        ((diagonal >= shift + 1) & (diagonal <= shift + 4), (diagonal >= shift - 4) & (diagonal <= shift - 1))
        for shift in range(-8, 9)
    ]
    tiles = []
    for y in range(0, height - TILE + 1, TILE):
        for x in range(0, width - TILE + 1, TILE):
            tile = black[y : y + TILE, x : x + TILE]
            score = max(abs(grid[above].mean() - grid[below].mean())
                        for grid in (tile, tile[:, ::-1]) for above, below in bands)
            tiles.append((float(score), x, y))
    tiles.sort(reverse=True)
    return {
        "path": str(path),
        "crop": crop,
        "width": width,
        "height": height,
        "rgbColors": len(colors),
        "dominantRgb": f"#{int(colors[dominant]):06x}",
        "dominantFraction": float(counts[dominant] / black.size),
        "blackPixels": int(black.sum()),
        "blackFraction": float(black.mean()),
        "meanMaxRgb": float(max_rgb.mean()),
        "meanBt709Luma": float((rgb @ np.array([.2126, .7152, .0722])).mean()),
        "p99MaxRgb": float(np.percentile(max_rgb, 99)),
        "alignedTiles": len(tiles),
        "flaggedTiles": sum(score >= threshold for score, _, _ in tiles),
        "medianJump": float(np.median([score for score, _, _ in tiles])) if tiles else 0.0,
        "maxJump": tiles[0][0] if tiles else 0.0,
        "strongestTiles": [{"x": x, "y": y, "jump": score} for score, x, y in tiles[:6]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("png", nargs="+", type=Path)
    parser.add_argument("--crop", type=parse_crop, help="left,top,right,bottom (default for 1280×784: 0,100,1280,748)")
    parser.add_argument("--threshold", type=float, default=0.25, help="minimum jump to flag a tile (default: 0.25)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    try:
        reports = [analyze(path, args.crop, args.threshold) for path in args.png]
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    if args.json:
        print(json.dumps(reports, indent=2))
        return
    for rep in reports:
        print(f"{rep['path']}: {rep['width']}×{rep['height']} crop={rep['crop']}")
        print(
            f"  RGB colors={rep['rgbColors']} dominant={rep['dominantRgb']} ({rep['dominantFraction']:.2%}) "
            f"black={rep['blackPixels']} pixels ({rep['blackFraction']:.2%})"
        )
        print(
            f"  luma BT.709={rep['meanBt709Luma']:.3f} mean_max_rgb={rep['meanMaxRgb']:.3f} "
            f"p99_max_rgb={rep['p99MaxRgb']:.1f}"
        )
        print(
            f"  aligned tiles={rep['alignedTiles']} flagged={rep['flaggedTiles']} threshold={args.threshold:g} "
            f"diagonal jump median={rep['medianJump']:.4f} max={rep['maxJump']:.4f}"
        )
        print("  strongest " + " ".join(f"({t['x']},{t['y']})={t['jump']:.4f}" for t in rep["strongestTiles"]))


if __name__ == "__main__":
    main()
