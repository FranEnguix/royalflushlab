"""Small residual networks for 32x32 images, with group normalization.

The CIFAR layout of He et al. (2016): a 3x3 convolution, then three stages of
16, 32 and 64 channels, with ``6 * blocks_per_stage + 2`` weighted layers. Group
normalization replaces batch normalization, whose running statistics depend on
each agent's own labels and make averaged models worse under label skew.
"""

from __future__ import annotations

import torch
from torch import nn

STAGE_CHANNELS = (16, 32, 64)
NORM_GROUPS = 8


def _conv(in_channels: int, out_channels: int, *, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, stride: int) -> None:
        super().__init__()
        self.residual = nn.Sequential(
            _conv(in_channels, out_channels, stride=stride),
            nn.GroupNorm(NORM_GROUPS, out_channels),
            nn.ReLU(),
            _conv(out_channels, out_channels),
            nn.GroupNorm(NORM_GROUPS, out_channels),
        )
        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(NORM_GROUPS, out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result: torch.Tensor = torch.relu(self.residual(x) + self.shortcut(x))
        return result


class SmallResNet(nn.Module):
    def __init__(
        self, *, in_channels: int, num_classes: int, blocks_per_stage: int, dropout: float
    ) -> None:
        super().__init__()
        first = STAGE_CHANNELS[0]
        layers: list[nn.Module] = [
            _conv(in_channels, first),
            nn.GroupNorm(NORM_GROUPS, first),
            nn.ReLU(),
        ]
        channels = first
        for stage, width in enumerate(STAGE_CHANNELS):
            for block in range(blocks_per_stage):
                stride = 2 if stage > 0 and block == 0 else 1
                layers.append(ResidualBlock(channels, width, stride=stride))
                channels = width
        self.features = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.features(x).mean(dim=(2, 3))
        result: torch.Tensor = self.classifier(self.dropout(pooled))
        return result
