import torch
from torch import Tensor

from .operators import compatible, image, positive


def kernel_otf(kernel: Tensor, size: tuple[int, int]) -> Tensor:
    if len(size) != 2 or any(type(d) is not int or d <= 0 for d in size):
        raise ValueError("Expected positive integer height and width")
    if kernel.ndim != 2 or kernel.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected a real 2D kernel")
    h, w = kernel.shape
    if h % 2 == 0 or w % 2 == 0 or h > size[0] or w > size[1]:
        raise ValueError("Kernel must have odd dimensions and fit the image")
    if not torch.isfinite(kernel).all() or kernel.min() < 0 or kernel.sum() <= 0:
        raise ValueError("Expected a nonnegative kernel with positive mass")
    psf = kernel.new_zeros(size)
    psf[:h, :w] = kernel / kernel.sum()
    return torch.fft.rfft2(torch.roll(psf, (-(h // 2), -(w // 2)), dims=(-2, -1)))


class CircularBlur:
    def __init__(self, kernel, size):
        self.size = tuple(size)
        self.otf = kernel_otf(kernel, self.size)
        self.power = self.otf.abs().square()

    def _spectrum(self, x):
        image(x)
        if (
            x.shape[-2:] != self.size
            or x.device != self.otf.device
            or x.dtype != self.otf.real.dtype
        ):
            raise ValueError("Image must match the blur size, dtype and device")
        return torch.fft.rfft2(x)

    def forward(self, x):
        return torch.fft.irfft2(self.otf * self._spectrum(x), s=self.size)

    def adjoint(self, y):
        return torch.fft.irfft2(self.otf.conj() * self._spectrum(y), s=self.size)

    def solve(self, y, z, mu):
        positive(mu, "mu")
        compatible(y, z)
        numerator = self.otf.conj() * self._spectrum(y) + mu * self._spectrum(z)
        return torch.fft.irfft2(numerator / (self.power + mu), s=self.size)
