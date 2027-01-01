import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

EXPECTED = {"Set12": 12, "BSD68": 68, "Kodak24": 24, "CBSD68": 68, "Urban100": 100}
GRAY = ("Set12", "BSD68")


def sigmas(name):
    return (15, 25, 30, 50) if name in GRAY else (25, 50)


def noise_seed(seed, dataset, name, sigma):
    key = f"{seed}/{dataset}/{name}/{sigma}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def read_rgb(path):
    with Image.open(path) as im:
        return np.array(ImageOps.exif_transpose(im).convert("RGB"))


def pixels_digest(rgb):
    digest = hashlib.sha256(str(rgb.shape).encode())
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def samples(root, training_manifest, seed=42):
    training = json.loads(training_manifest.read_text(encoding="utf-8"))
    excluded = {record["sha256"] for record in training["sources"]}
    for name, expected in EXPECTED.items():
        paths = sorted(
            p for p in (root / name).glob("*") if p.suffix.lower() in (".png", ".bmp", ".jpg")
        )
        if len(paths) != expected:
            raise ValueError(f"{name}: expected {expected} files, found {len(paths)}")
        seen = set()
        for path in paths:
            rgb = read_rgb(path)
            key = pixels_digest(rgb)
            if key in excluded or key in seen:
                raise ValueError(f"Duplicate or training overlap: {path}")
            seen.add(key)
            yield {
                "dataset": name,
                "file": path.relative_to(root).as_posix(),
                "mode": "L" if name in GRAY else "RGB",
                "sha256": key,
                "height": rgb.shape[0],
                "width": rgb.shape[1],
                "seeds": {str(s): noise_seed(seed, name, path.name, s) for s in sigmas(name)},
            }


def build_manifest(root, training_manifest, output, seed=42):
    rows = list(samples(root, training_manifest, seed))
    record = {
        "seed": seed,
        "training_manifest": hashlib.sha256(training_manifest.read_bytes()).hexdigest(),
        "images": rows,
    }
    output.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("training_manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(build_manifest(args.root, args.training_manifest, args.output, args.seed))
