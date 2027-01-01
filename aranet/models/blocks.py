from torch import Tensor, nn

from .layers import DepthwiseSeparableConv


class GroupedResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, groups: int = 2):
        super().__init__()
        if groups < 1 or in_channels % groups or out_channels % groups:
            raise ValueError("Positive groups must divide both input and output channels")
        self.branch = nn.Sequential(
            DepthwiseSeparableConv(in_channels, 2 * out_channels, groups=groups),
            nn.GELU(),
            DepthwiseSeparableConv(2 * out_channels, out_channels),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.skip(x) + self.branch(x)


def stage(channels: int, depth: int, groups: int) -> nn.Sequential:
    if depth < 1:
        raise ValueError("Each stage needs at least one block")
    return nn.Sequential(*(GroupedResidualBlock(channels, channels, groups) for _ in range(depth)))


def validate_stages(widths: tuple[int, ...], depths: tuple[int, ...], groups: int) -> None:
    if len(widths) < 2 or len(widths) != len(depths):
        raise ValueError("Provide matching widths and depths for at least two scales")
    if groups < 1 or any(w < 1 or w % groups for w in widths):
        raise ValueError("All widths must be positive and divisible by groups")
    if any(d < 1 for d in depths):
        raise ValueError("Depths must be positive")
