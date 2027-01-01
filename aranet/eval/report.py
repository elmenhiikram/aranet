import csv
from collections import defaultdict
from statistics import fmean

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def save_panel(path, noisy, restored, clean):
    height, width = clean.shape[:2]
    canvas = Image.new("RGB", (3 * width, height + 32), "#172b40")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)
    for i, (label, sample) in enumerate(
        zip(("Noisy", "ARANet", "Ground truth"), (noisy, restored, clean))
    ):
        view = Image.fromarray(np.rint(sample.clip(0, 1) * 255).astype("uint8"))
        canvas.paste(view, (width * i, 32))
        draw.text((width * i + 6, 6), label, fill="white", font=font)
    canvas.save(path)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset"], row["sigma"]].append(row)
    for (dataset, sigma), items in sorted(grouped.items()):
        scores = {
            key: fmean(row[key] for row in items)
            for key in ("noisy_psnr", "noisy_ssim", "psnr", "ssim")
        }
        yield {"dataset": dataset, "sigma": sigma, "images": len(items), **scores}
