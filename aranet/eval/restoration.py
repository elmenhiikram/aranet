import argparse
import csv
import hashlib
import json
import platform
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import h5py
import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat

from aranet.restoration.deblur import CircularBlur
from aranet.restoration.hqs import Schedule, hqs
from aranet.restoration.operators import degrade
from aranet.restoration.sr import BackProjection
from aranet.restoration.sr_operator import BlurDecimate, gaussian_kernel


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_prior(path, channels, device):
    from aranet.models import ARANet

    state = torch.load(path, map_location="cpu", weights_only=True)
    config = state["model_config"]
    model = ARANet(**config)
    if model.image_channels != channels:
        raise ValueError(
            f"Checkpoint requires {model.image_channels} channels, expected {channels}"
        )
    model.load_state_dict(state["model_state_dict"], strict=True)
    return model.eval().to(device), {
        "sha256": digest(path),
        "model": config,
        "epoch": state["epoch"],
        "training_manifest": state["manifest_sha256"],
    }


def read_image(path, channels, scale, device):
    with Image.open(path) as im:
        pixels = np.array(im.convert("L" if channels == 1 else "RGB"))
    h, w = pixels.shape[:2]
    x = torch.from_numpy(pixels).reshape(h, w, channels).permute(2, 0, 1).unsqueeze(0)
    return (
        x[..., : h - h % scale, : w - w % scale].to(device=device, dtype=torch.float32).contiguous()
        / 255
    )


def array(tensor):
    x = tensor[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    return x[:, :, 0] if x.shape[-1] == 1 else x


def numbered_kernel(root, family, index, device):
    if family == "levin":
        with h5py.File(root / "kernels/Levin09.mat") as file:
            ref = file["kernels"][index - 1, 0]
            values = file[ref][:].T.copy()
    elif family == "usrnet":
        values = loadmat(root / "kernels/kernels_12.mat")["kernels"][0, index - 1]
    else:
        raise ValueError("Unknown kernel family")
    return torch.as_tensor(values, dtype=torch.float32, device=device)


def cases(assets, benchmarks, cfg, limit):
    for name, index, sigma in [("woman", 6, 0.02), ("bird", 4, 0.04), ("butterfly", 3, 0.06)]:
        yield (
            "table3",
            "Set5",
            assets / f"testsets/set5/{name}_GT.bmp",
            1,
            1,
            "levin",
            index,
            sigma**2,
        )
    for name, index in [("butterfly", 2), ("leaves", 4), ("starfish", 8)]:
        yield (
            "table4",
            "Set3C",
            assets / f"testsets/set3c/{name}.png",
            3,
            2,
            "usrnet",
            index,
            cfg["table4_variance"],
        )
    for group, channels, folder, count in [
        ("Set3C", 3, assets / "testsets/set3c", 3),
        ("Set12", 1, benchmarks / "Set12", 12),
        ("BSD68", 1, benchmarks / "BSD68", 68),
    ]:
        paths = sorted(folder.glob("*.png"))
        if len(paths) != count:
            raise ValueError(f"{group}: expected {count} images, got {len(paths)}")
        for path in paths[:limit]:
            for scale in cfg["scales"]:
                for sigma in cfg["blur_sigmas"]:
                    for variance in cfg["noise_variances"]:
                        yield "grid", group, path, channels, scale, "gaussian", sigma, variance


def evaluate(case, cfg, assets, models, device, output):
    from .metrics import psnr, ssim

    task, group, path, channels, scale, family, value, variance = case
    token = f"{cfg['seed']}/{task}/{group}/{path.name}/{scale}/{family}/{value}/{variance}"
    seed = int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "big")
    x = read_image(path, channels, scale, device)
    kernel = (
        gaussian_kernel(value, device=device)
        if family == "gaussian"
        else numbered_kernel(assets, family, value, device)
    )
    size = x.shape[-2:]
    if scale == 1:
        operator = CircularBlur(kernel, size)
        solver = operator
    else:
        operator = BlurDecimate(kernel, size, scale)
        solver = BackProjection(operator, **cfg["ibp"])
    y = degrade(operator, x, variance**0.5, seed)
    initial = y if scale == 1 else solver.initial(y)
    result, trace = hqs(y, initial, solver.solve, models[channels], Schedule(**cfg["hqs"]))
    clean, before, after = map(array, (x, initial, result))
    if task != "grid":
        views = np.concatenate((before, after, clean), axis=1)
        Image.fromarray(np.rint(views * 255).astype(np.uint8)).save(
            output / f"{task}_{path.stem}.png"
        )
    return {
        "task": task,
        "dataset": group,
        "image": path.name,
        "input_sha256": digest(path),
        "channels": channels,
        "height": size[0],
        "width": size[1],
        "scale": scale,
        "kernel": family,
        "kernel_value": value,
        "variance": variance,
        "seed": seed,
        "initial_psnr": psnr(clean, before),
        "initial_ssim": ssim(clean, before),
        "psnr": psnr(clean, after),
        "ssim": ssim(clean, after),
        "trace": json.dumps(trace),
    }


def aggregate(rows):
    fields = ("task", "dataset", "scale", "kernel", "kernel_value", "variance")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    for key, members in groups.items():
        yield {
            **dict(zip(fields, key)),
            "count": len(members),
            **{
                field: fmean(row[field] for row in members)
                for field in ("initial_psnr", "initial_ssim", "psnr", "ssim")
            },
        }


@torch.inference_mode()
def run(args):
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if any(not np.isfinite(v) or v < 0 for v in [*cfg["noise_variances"], cfg["table4_variance"]]):
        raise ValueError("Expected nonnegative finite variances")
    if args.limit is not None and args.limit < 1:
        raise ValueError("Expected a positive per-dataset limit")
    models, provenance = {}, {}
    for channels, path in [(1, args.gray), (3, args.rgb)]:
        models[channels], provenance[channels] = load_prior(path, channels, args.device)
    all_cases = list(cases(args.assets, args.benchmarks, cfg, args.limit))
    missing = sorted({str(case[2]) for case in all_cases if not case[2].is_file()})
    if missing:
        raise FileNotFoundError(f"Missing evaluation inputs: {missing}")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    details = {
        "config": cfg,
        "checkpoints": provenance,
        "device": args.device,
        "limit": args.limit,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "threads": torch.get_num_threads(),
        "kernels": {p.name: digest(p) for p in (args.assets / "kernels").glob("*.mat")},
    }
    (output / "run.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    rows = []
    with (output / "cases.csv").open("x", encoding="utf-8", newline="") as stream:
        for i, case in enumerate(all_cases, 1):
            row = evaluate(case, cfg, args.assets, models, args.device, output)
            if i == 1:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            if i % 25 == 0 or i == len(all_cases) or i == 6:
                stream.flush()
                print(f"{i}/{len(all_cases)}", flush=True)
    summary = list(aggregate(rows))
    with (output / "summary.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("assets", "benchmarks", "gray", "rgb", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/restoration.json"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run(parser.parse_args())
