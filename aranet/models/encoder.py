from itertools import pairwise

from torch import Tensor, nn

from .blocks import stage, validate_stages
from .layers import DepthwiseSeparableConv


class Encoder(nn.Module):
    def __init__(
        self, in_channels: int, widths: tuple[int, ...], depths: tuple[int, ...], groups: int
    ):
        super().__init__()
        validate_stages(widths, depths, groups)
        self.head = DepthwiseSeparableConv(in_channels, widths[0])
        self.stages = nn.ModuleList(stage(w, d, groups) for w, d in zip(widths, depths))
        self.down = nn.ModuleList(
            DepthwiseSeparableConv(a, b, stride=2) for a, b in pairwise(widths)
        )

    def forward(self, x: Tensor) -> tuple[Tensor, list[Tensor]]:
        x = self.head(x)
        skips = []
        for block, downsample in zip(self.stages, self.down):
            skips.append(block(x))
            x = downsample(skips[-1])
        return self.stages[-1](x), skips
