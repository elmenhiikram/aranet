import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

TILE = 480
SOURCES = ("bsd", "waterloo", "div2k", "flickr2k")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def images(folder):
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTENSIONS and p.is_file())


def decode(path):
    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert("RGB"))


def fingerprint(pixels):
    digest = hashlib.sha256(str(pixels.shape).encode())
    digest.update(pixels.tobytes())
    return digest.hexdigest()


def tiles(pixels):
    h, w = pixels.shape[:2]
    if min(h, w) < TILE:
        pixels = np.pad(
            pixels, ((0, max(0, TILE - h)), (0, max(0, TILE - w)), (0, 0)), mode="reflect"
        )
    for y in range(0, pixels.shape[0] - TILE + 1, TILE):
        for x in range(0, pixels.shape[1] - TILE + 1, TILE):
            yield x, y, pixels[y : y + TILE, x : x + TILE]


def prepare(root: Path, output: Path, *, pilot=False):
    root, output = root.resolve(), output.resolve()
    if output.is_relative_to(root) or output.exists():
        raise ValueError("Choose a new output directory outside the input tree")
    folders = {(name, split): root / name / split for name in SOURCES for split in ("val", "train")}
    evaluation = images(root / "eval")
    if not evaluation:
        raise ValueError("Provide the held-out evaluation images in eval/")
    known = {}
    for path in evaluation:
        known[fingerprint(decode(path))] = "eval"
    sources, records, excluded = [], [], []
    counts = {name: Counter(train=0, val=0, excluded=0, tiles=0) for name in SOURCES}
    output.mkdir(parents=True)
    for split in ("val", "train"):
        for name in SOURCES:
            for path in images(folders[name, split]):
                relative = path.relative_to(root).as_posix()
                reason = None
                if path.resolve() != path or any(
                    part.lower()
                    in {"test", "eval", "bsd68", "cbsd68", "set12", "kodak24", "urban100"}
                    for part in path.relative_to(root).parts
                ):
                    reason = "reserved path or link"
                else:
                    try:
                        pixels = decode(path)
                    except (OSError, ValueError):
                        reason = "decode failed"
                    else:
                        key = fingerprint(pixels)
                        if key in known:
                            reason = "duplicate of " + known[key]
                        elif min(pixels.shape[:2]) < 30:
                            reason = "shorter than one patch"
                if reason:
                    excluded.append({"path": relative, "reason": reason})
                    counts[name]["excluded"] += 1
                    continue
                known[key] = relative
                h, w = pixels.shape[:2]
                sources.append(
                    {
                        "source": name,
                        "path": relative,
                        "sha256": key,
                        "width": w,
                        "height": h,
                        "split": split,
                    }
                )
                counts[name][split] += 1
                for x, y, tile in tiles(pixels):
                    filename = f"{len(records):07d}.png"
                    Image.fromarray(tile).save(output / filename)
                    records.append(
                        {
                            "file": filename,
                            "source_index": len(sources) - 1,
                            "x": x,
                            "y": y,
                            "pad_right": max(0, TILE - w),
                            "pad_bottom": max(0, TILE - h),
                        }
                    )
                    counts[name]["tiles"] += 1
    manifest = {
        "tile_size": TILE,
        "pilot": pilot,
        "evaluation_images": len(evaluation),
        "counts": counts,
        "sources": sources,
        "tiles": records,
        "excluded": excluded,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not any(c["val"] for c in counts.values()) or not any(c["train"] for c in counts.values()):
        raise ValueError("At least one distinct training and validation image is required")
    if not pilot and not all(c["train"] for c in counts.values()):
        raise ValueError("Full preparation requires all four sources")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.output, pilot=args.pilot)["counts"], indent=2))
