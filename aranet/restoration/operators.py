import math
from typing import Protocol

import torch
from torch import Tensor


class Operator(Protocol):
    def forward(self, x: Tensor) -> Tensor: ...
    def adjoint(self, y: Tensor) -> Tensor: ...


def image(x: Tensor):
    if x.ndim != 4 or min(x.shape) < 1 or x.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected nonempty NCHW float32 or float64 tensor")


def compatible(actual, expected):
    if (actual.shape, actual.dtype, actual.device) != (
        expected.shape,
        expected.dtype,
        expected.device,
    ):
        raise ValueError("Incompatible image shape, dtype or device")


def positive(value, name):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


class Identity:
    def forward(self, x):
        image(x)
        return x

    def adjoint(self, y):
        return self.forward(y)

    def solve(self, y, z, mu):
        positive(mu, "mu")
        image(y)
        compatible(y, z)
        return (y + mu * z) / (1 + mu)


def degrade(operator: Operator, x, sigma, seed):
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("Noise standard deviation must be finite and nonnegative")
    clean = operator.forward(x)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(clean.shape, generator=generator, dtype=clean.dtype)
    return clean + sigma * noise.to(clean.device)
