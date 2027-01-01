import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .benchmarks import pixels_digest, read_rgb
from .metrics import psnr, ssim
from .report import save_panel, summarize, write_csv


def noisy_image(clean, sigma, seed):
    rng = np.random.default_rng(seed)
    return clean + rng.standard_normal(clean.shape, dtype=np.float32) * (sigma / 255)


def load_model(checkpoint, device):
    from aranet.models import ARANet

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ARANet(**state["model_config"])
    model.load_state_dict(state["model_state_dict"], strict=True)
    return model.to(device).eval(), state


@torch.inference_mode()
def restore(model, noisy, sigma, device):
    image = torch.as_tensor(noisy, device=device, dtype=torch.float32)
    image = image.reshape(*image.shape[:2], -1).permute(2, 0, 1).unsqueeze(0)
    level = torch.full_like(image[:, :1], sigma / 255)
    estimate = model(image, level)
    if estimate.shape != image.shape or not torch.isfinite(estimate).all():
        raise ValueError("Invalid prediction")
    return estimate[0].permute(1, 2, 0).cpu().numpy().reshape(noisy.shape).clip(0, 1)


def measure(clean, noisy, restored):
    baseline = noisy.clip(0, 1)
    return {
        "noisy_psnr": psnr(clean, baseline),
        "noisy_ssim": ssim(clean, baseline),
        "psnr": psnr(clean, restored),
        "ssim": ssim(clean, restored),
    }


def evaluate(model, entries, root, output, device, limit=None):
    counts = Counter()
    for row in entries:
        name = row["dataset"]
        if limit is not None and counts[name] >= limit:
            continue
        rgb = read_rgb(root / row["file"])
        if pixels_digest(rgb) != row["sha256"]:
            raise ValueError(f"Image changed: {row['file']}")
        pixels = np.asarray(Image.fromarray(rgb).convert("L")) if row["mode"] == "L" else rgb
        clean = pixels.astype(np.float32) / 255
        for value, seed in row["seeds"].items():
            sigma = int(value)
            noisy = noisy_image(clean, sigma, seed)
            estimate = restore(model, noisy, sigma, device)
            if not counts[name]:
                save_panel(output / f"{name}_{sigma}.png", noisy, estimate, clean)
            yield {
                "dataset": name,
                "file": row["file"],
                "sigma": sigma,
                "seed": seed,
                **measure(clean, noisy, estimate),
            }
        counts[name] += 1


def run(root, manifest, checkpoint, output, device="cpu", limit=None):
    if limit is not None and limit < 1:
        raise ValueError("Limit must be positive")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    model, state = load_model(checkpoint, device)
    if state["manifest_sha256"] != data["training_manifest"]:
        raise ValueError("Rebuild the benchmark exclusions for this checkpoint")
    mode = "L" if model.image_channels == 1 else "RGB"
    entries = [row for row in data["images"] if row["mode"] == mode]
    if not entries:
        raise ValueError("No images match the checkpoint channel count")
    output.mkdir(parents=True, exist_ok=False)
    with checkpoint.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    info = {
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": checkpoint_hash,
        "mode": mode,
        "seed": data["seed"],
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "model": state["model_config"],
        "epoch": state["epoch"],
        "limit_per_set": limit,
        "device": device,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }
    (output / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    rows = list(evaluate(model, entries, root, output, device, limit))
    write_csv(output / "images.csv", rows)
    write_csv(output / "summary.csv", list(summarize(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "manifest", "checkpoint", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--limit", type=int)
    run(**vars(parser.parse_args()))
