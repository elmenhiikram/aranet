import math

import torch

from .deblur import CircularBlur
from .operators import image, positive


def gaussian_kernel(sigma, *, dtype=torch.float32, device="cpu"):
    positive(sigma, "sigma")
    radius = math.ceil(3 * sigma)
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    weights = torch.exp(-0.5 * (coords / sigma) ** 2)
    weights = weights / weights.sum()
    return torch.outer(weights, weights)


class BlurDecimate:
    def __init__(self, kernel, size, scale, phase=(0, 0)):
        if (
            type(scale) is not int
            or scale not in (2, 3)
            or len(size) != 2
            or any(type(n) is not int or n <= 0 or n % scale for n in size)
        ):
            raise ValueError("HR dimensions must be divisible by scale 2 or 3")
        if len(phase) != 2 or any(type(p) is not int or not 0 <= p < scale for p in phase):
            raise ValueError("Invalid sampling phase")
        self.blur = CircularBlur(kernel, size)
        self.scale = scale
        self.lr_size = tuple(n // scale for n in size)
        self.rows = slice(phase[0], None, scale)
        self.cols = slice(phase[1], None, scale)

    def forward(self, x):
        return self.blur.forward(x)[..., self.rows, self.cols]

    def adjoint(self, y):
        image(y)
        if y.shape[-2:] != self.lr_size:
            raise ValueError("Unexpected LR dimensions")
        expanded = y.new_zeros((*y.shape[:2], *self.blur.size))
        expanded[..., self.rows, self.cols] = y
        return self.blur.adjoint(expanded)
