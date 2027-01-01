import torch


def add_awgn(clean, sigma=None, *, generator=None):
    if clean.ndim != 3 or not clean.is_floating_point():
        raise ValueError("Expected a floating-point CHW image")
    if sigma is None:
        sigma = torch.rand((), generator=generator).item() * 75
    if not 0 <= sigma <= 75:
        raise ValueError("Expected sigma in [0, 75]")
    level = sigma / 255
    noise = torch.randn(clean.shape, dtype=clean.dtype, device=clean.device, generator=generator)
    return clean + level * noise, clean.new_full((1, *clean.shape[-2:]), level)
