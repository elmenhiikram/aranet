import torch
from torch import Tensor, nn


def gate(channels: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels, hidden, 1),
        nn.GELU(),
        nn.Conv2d(hidden, channels, 1),
        nn.Sigmoid(),
    )


class FSA(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        if channels < 1 or reduction < 1:
            raise ValueError("Channels and reduction must be positive")
        self.frequency = gate(channels, max(1, channels // reduction))
        self.spatial = gate(1, 1)

    def forward(self, x: Tensor) -> Tensor:
        dims = (-2, -1)
        signal = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        spectrum = torch.fft.fft2(signal, norm="ortho")
        magnitude = torch.fft.fftshift(spectrum.abs(), dim=dims)
        weights = self.frequency(magnitude.mean(dims, keepdim=True).to(x.dtype))
        filtered = torch.fft.ifft2(spectrum * weights.to(signal.dtype), norm="ortho").real
        mask = self.spatial(x.mean(dim=1, keepdim=True))
        return x + filtered.to(x.dtype) * mask
