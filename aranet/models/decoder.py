from torch import Tensor, nn

from .blocks import stage, validate_stages
from .layers import DepthwiseSeparableConv


class Decoder(nn.Module):
    def __init__(
        self, out_channels: int, widths: tuple[int, ...], depths: tuple[int, ...], groups: int
    ):
        super().__init__()
        validate_stages(widths, depths, groups)
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(widths[i], widths[i - 1], 2, stride=2)
            for i in range(len(widths) - 1, 0, -1)
        )
        self.stages = nn.ModuleList(
            stage(widths[i], depths[i], groups) for i in range(len(widths) - 2, -1, -1)
        )
        self.tail = DepthwiseSeparableConv(widths[0], out_channels)

    def forward(self, x: Tensor, skips: list[Tensor]) -> Tensor:
        if len(skips) != len(self.up):
            raise ValueError("Expected one skip per decoder stage")
        for upsample, block, skip in zip(self.up, self.stages, reversed(skips)):
            x = upsample(x)
            h, w = skip.shape[-2:]
            x = block(x[..., :h, :w] + skip)
        return self.tail(x)
