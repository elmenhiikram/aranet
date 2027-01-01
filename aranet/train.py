import argparse
import hashlib
import json
import math
import platform
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import PIL
import tensorboard
import torch
from torch.nn.functional import l1_loss
from torch.utils.tensorboard import SummaryWriter

from .checkpoint import restore, save_checkpoint
from .config import Config
from .data.dataset import loader
from .models import ARANet


def train_step(model, optimizer, batch):
    model.train()
    noisy, level, target = batch
    optimizer.zero_grad(set_to_none=True)
    loss = l1_loss(model(noisy, level), target)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def validate(model, batches, device):
    previous = model.training
    model.eval()
    total, count = 0.0, 0
    try:
        for batch in batches:
            noisy, level, clean = (v.to(device) for v in batch)
            total += l1_loss(model(noisy, level), clean, reduction="sum").item()
            count += clean.numel()
    finally:
        model.train(previous)
    if not count or not math.isfinite(total):
        raise ValueError("Empty or nonfinite validation")
    return total / count


def run(cfg, manifest, output, *, resume=False, until=None):
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device
    )
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    model = ARANet(**cfg.model_config()).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=cfg.lr_decay)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    config = asdict(cfg)
    val = loader(manifest, "val", cfg, 0)
    start, step, best = 0, 0, math.inf
    if resume:
        start, step, best = restore(output / "last.pt", model, optimizer, scheduler, config, digest)
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh run directory or --resume")
    end = cfg.epochs if until is None else until
    if not start < end <= cfg.epochs:
        raise ValueError("End epoch must exceed the completed epoch and stay within the schedule")
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "config": config,
        "model_config": cfg.model_config(),
        "manifest_sha256": digest,
        "device": device,
        "threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "tensorboard": tensorboard.__version__,
    }
    if not resume:
        (output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with SummaryWriter(str(output / "events"), purge_step=step + 1 if resume else None) as writer:
        for epoch in range(start, end):
            batches = loader(manifest, "train", cfg, epoch)
            if len(batches.dataset) < cfg.batch_size:
                raise ValueError("Increase repeats or reduce batch_size to fill a batch")
            losses = []
            for batch in batches:
                loss = train_step(model, optimizer, tuple(v.to(device) for v in batch))
                losses.append(loss)
                step += 1
                writer.add_scalar("train/l1", loss, step)
            score = validate(model, val, device)
            lr = optimizer.param_groups[0]["lr"]
            writer.add_scalar("validation/l1", score, step)
            writer.add_scalar("train/lr", lr, step)
            scheduler.step()
            improved = score < best
            best = min(best, score)
            row = {
                "epoch": epoch + 1,
                "step": step,
                "train_l1": sum(losses) / len(losses),
                "val_l1": score,
                "best": best,
                "lr": lr,
            }
            save_checkpoint(output / "last.pt", model, optimizer, scheduler, **metadata, **row)
            if improved:
                save_checkpoint(output / "best.pt", model, optimizer, scheduler, **metadata, **row)
            with (output / "metrics.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(row) + "\n")
            writer.flush()
            print(json.dumps(row), flush=True)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/train.json"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--until", type=int)
    args = parser.parse_args()
    run(Config.load(args.config), args.manifest, args.output, resume=args.resume, until=args.until)
