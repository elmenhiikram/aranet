import math
from dataclasses import dataclass

import torch

from .operators import compatible, image, positive


@dataclass(frozen=True)
class Schedule:
    iterations: int = 2
    mu_start: float = 0.04
    mu_end: float = 0.64
    regularization: float = 0.0016

    def __post_init__(self):
        if type(self.iterations) is not int or self.iterations < 1:
            raise ValueError("iterations must be a positive integer")
        for name in ("mu_start", "mu_end", "regularization"):
            positive(getattr(self, name), name)
        if self.mu_end < self.mu_start:
            raise ValueError("Expected nondecreasing mu")

    def values(self):
        for i in range(self.iterations):
            fraction = i / max(1, self.iterations - 1)
            mu = self.mu_start * (self.mu_end / self.mu_start) ** fraction
            yield mu, math.sqrt(self.regularization / mu)


@torch.inference_mode()
def hqs(y, initial, solve, prior, schedule=Schedule()):
    image(y)
    image(initial)
    if initial.shape[:2] != y.shape[:2] or initial.device != y.device or initial.dtype != y.dtype:
        raise ValueError("Inconsistent observation and initial estimate")
    z = initial
    history = []
    for k, (mu, sigma) in enumerate(schedule.values(), 1):
        x = solve(y, z, mu)
        compatible(x, z)
        if not torch.isfinite(x).all():
            raise FloatingPointError("Nonfinite data update")
        level = torch.full_like(x[:, :1], sigma)
        result = prior(x, level)
        compatible(result, z)
        if not torch.isfinite(result).all():
            raise FloatingPointError("Nonfinite prior output")
        history.append(
            {
                "iteration": k,
                "mu": mu,
                "sigma": sigma,
                "change_rms": (result - z).square().mean().sqrt().item(),
            }
        )
        z = result
    return z, history
