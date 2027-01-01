import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .noise import add_awgn
from .prepare import TILE


def augment(patch, horizontal, vertical, turns):
    if horizontal:
        patch = patch.flip(-1)
    if vertical:
        patch = patch.flip(-2)
    return patch.rot90(turns, (-2, -1))


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


class Patches(Dataset):
    def __init__(self, manifest, split, channels, seed, repeats=1):
        path = Path(manifest)
        data = json.loads(path.read_text(encoding="utf-8"))
        if split not in ("train", "val") or data["tile_size"] != TILE:
            raise ValueError("Invalid split or tile size")
        if not data["pilot"] and not all(c["train"] for c in data["counts"].values()):
            raise ValueError("Incomplete training sources")
        self.files = [
            path.parent / t["file"]
            for t in data["tiles"]
            if data["sources"][t["source_index"]]["split"] == split
        ]
        if not self.files:
            raise ValueError(f"No tiles found for {split}")
        self.train = split == "train"
        self.seed = seed
        self.repeats = repeats if self.train else 1
        self.mode = "RGB" if channels == 3 else "L"

    def __len__(self):
        return len(self.files) * self.repeats

    def __getitem__(self, index):
        rng = torch.Generator().manual_seed(self.seed + index)
        x, y = torch.randint(TILE - 30 + 1, (2,), generator=rng).tolist()
        with Image.open(self.files[index % len(self.files)]) as image:
            if image.size != (TILE, TILE):
                raise ValueError("Unexpected tile size")
            crop = image.crop((x, y, x + 30, y + 30)).convert(self.mode)
            clean = (
                torch.from_numpy(np.array(crop)).reshape(30, 30, -1).permute(2, 0, 1).float() / 255
            )
        if self.train:
            h, v, k = torch.randint(4, (3,), generator=rng).tolist()
            clean = augment(clean, h % 2, v % 2, k)
        noisy, level = add_awgn(clean, None if self.train else 25, generator=rng)
        return noisy, level, clean


def loader(manifest, split, cfg, epoch):
    seed = cfg.seed + (epoch + 1) * 1_000_003 if split == "train" else cfg.seed
    dataset = Patches(manifest, split, cfg.image_channels, seed, cfg.repeats)
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        drop_last=dataset.train,
        shuffle=dataset.train,
        num_workers=cfg.workers,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
    )
