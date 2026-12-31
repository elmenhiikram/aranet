import torch
from torch import Tensor, nn

from .csa import CSA
from .decoder import Decoder
from .encoder import Encoder
from .fsa import FSA


class ARANet(nn.Module):
    def __init__(
        self,
        image_channels: int = 3,
        widths: tuple[int, ...] = (128, 256, 512, 1024),
        depths: tuple[int, ...] = (2, 2, 2, 8),
        groups: int = 2,
        use_csa: bool = True,
        use_fsa: bool = True,
    ):
        super().__init__()
        if image_channels not in (1, 3):
            raise ValueError("image_channels must be 1 or 3")
        self.image_channels = image_channels
        self.encoder = Encoder(image_channels + 1, widths, depths, groups)
        self.csa = CSA() if use_csa else nn.Identity()
        self.fsa = FSA(widths[-1]) if use_fsa else nn.Identity()
        self.decoder = Decoder(image_channels, widths, depths, groups)

    def forward(self, image: Tensor, noise_map: Tensor) -> Tensor:
        if image.ndim != 4 or image.shape[1] != self.image_channels or min(image.shape) < 1:
            raise ValueError(f"Expected a nonempty image of shape (N, {self.image_channels}, H, W)")
        n, _, h, w = image.shape
        if noise_map.shape != (n, 1, h, w):
            raise ValueError("noise_map must have shape (N, 1, H, W) matching image")
        if not image.is_floating_point() or image.dtype != noise_map.dtype:
            raise TypeError("image and noise_map must share a floating-point dtype")
        if image.device != noise_map.device:
            raise ValueError("image and noise_map must be on the same device")
        features, skips = self.encoder(torch.cat((image, noise_map), dim=1))
        refined = self.fsa(self.csa(features))
        return image + self.decoder(refined, skips)
