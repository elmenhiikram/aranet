import math
from dataclasses import dataclass

import torch.nn.functional as F

from .operators import compatible, image, positive
from .sr_operator import BlurDecimate


@dataclass
class BackProjection:
    operator: BlurDecimate
    steps: int = 4
    step_size: float = 1.0
    tolerance: float = 1e-6

    def __post_init__(self):
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError("Expected a positive number of steps")
        if not 0 < self.step_size < 2 or not math.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("Require 0 < step_size < 2 and finite nonnegative tolerance")

    def initial(self, y):
        image(y)
        if y.shape[-2:] != self.operator.lr_size:
            raise ValueError("Unexpected LR size")
        return F.interpolate(
            y, scale_factor=self.operator.scale, mode="bicubic", align_corners=False
        )

    def solve(self, y, z, mu):
        positive(mu, "mu")
        x = z
        for _ in range(self.steps):
            prediction = self.operator.forward(x)
            compatible(y, prediction)
            gradient = self.operator.adjoint(prediction - y) + mu * (x - z)
            change = (self.step_size / (1 + mu)) * gradient
            x = x - change
            if self.tolerance and change.abs().max().item() <= self.tolerance:
                break
        return x
