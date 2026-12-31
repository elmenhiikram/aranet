import torch
from torch import Tensor, nn


class CSA(nn.Module):
    def __init__(self, kernel_size: int = 5):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("ECA kernel size must be odd and positive")
        self.channel = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.spatial = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x: Tensor) -> Tensor:
        pooled = x.mean(dim=(-2, -1)).unsqueeze(1)
        weight = self.channel(pooled).sigmoid().transpose(1, 2).unsqueeze(-1)
        x = x * weight
        summary = torch.cat((x.amax(1, keepdim=True), x.mean(1, keepdim=True)), dim=1)
        return x * self.spatial(summary).sigmoid()
