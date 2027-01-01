import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    seed: int = 42
    device: str = "auto"
    workers: int = 0
    epochs: int = 100
    batch_size: int = 64
    lr: float = 1e-4
    lr_decay: float = 1.0
    repeats: int = 1
    image_channels: int = 3
    widths: tuple[int, ...] = (128, 256, 512, 1024)
    depths: tuple[int, ...] = (2, 2, 2, 8)
    groups: int = 2

    def __post_init__(self):
        for field in ("widths", "depths"):
            values = getattr(self, field)
            if not isinstance(values, (tuple, list)):
                raise TypeError(f"{field} must be an array")
            object.__setattr__(self, field, tuple(values))
        positive = (
            self.epochs,
            self.batch_size,
            self.repeats,
            self.groups,
            self.image_channels,
            *self.widths,
            *self.depths,
        )
        if any(type(v) is not int or v < 1 for v in positive):
            raise ValueError("Training sizes and model dimensions must be positive integers")
        if len(self.widths) != len(self.depths) or len(self.widths) < 2:
            raise ValueError("Provide one depth per scale and at least two scales")
        if self.image_channels not in (1, 3) or any(w % self.groups for w in self.widths):
            raise ValueError("Expected gray or RGB and widths divisible by groups")
        if self.device not in ("cpu", "cuda", "auto"):
            raise ValueError("Expected auto, cpu or cuda")
        if (
            any(type(v) is not int or v < 0 for v in (self.seed, self.workers))
            or self.seed >= 2**32
        ):
            raise ValueError("Expected a 32-bit seed and nonnegative worker count")
        if (
            any(
                type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                for v in (self.lr, self.lr_decay)
            )
            or self.lr_decay > 1
        ):
            raise ValueError("Expected positive lr and lr_decay in (0, 1]")

    def model_config(self):
        return {k: getattr(self, k) for k in ("image_channels", "widths", "depths", "groups")}

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
