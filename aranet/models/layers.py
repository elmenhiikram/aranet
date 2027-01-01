from torch import nn


class DepthwiseSeparableConv(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        groups: int = 1,
    ):
        if min(in_channels, out_channels, kernel_size, stride, groups) < 1:
            raise ValueError("Channel counts, kernel size, stride and groups must be positive")
        if in_channels % groups or out_channels % groups:
            raise ValueError("Input and output channels must be divisible by groups")
        if padding is None:
            if kernel_size % 2 == 0:
                raise ValueError("Even kernels require explicit padding")
            padding = kernel_size // 2
        if padding < 0:
            raise ValueError("Padding cannot be negative")
        super().__init__(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size,
                stride,
                padding,
                groups=in_channels,
                bias=False,
            ),
            nn.Conv2d(in_channels, out_channels, 1, groups=groups),
        )
