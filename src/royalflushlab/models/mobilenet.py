"""MobileNetV3-Small wrapper with randomly initialized (not pretrained) weights.

Pretrained weights are an uncontrolled external input that would break
reproducibility from the run seed alone (design_decisions.md, item 6), so
this always constructs the architecture with ``weights=None``.
"""

from __future__ import annotations

from torch import nn
from torchvision.models import mobilenet_v3_small


def build_mobilenet_v3_small(*, in_channels: int, num_classes: int) -> nn.Module:
    model = mobilenet_v3_small(weights=None, num_classes=num_classes)
    if in_channels != 3:
        first_conv = model.features[0][0]
        assert isinstance(first_conv, nn.Conv2d)
        model.features[0][0] = nn.Conv2d(
            in_channels,
            first_conv.out_channels,
            kernel_size=first_conv.kernel_size,  # type: ignore[arg-type]
            stride=first_conv.stride,  # type: ignore[arg-type]
            padding=first_conv.padding,  # type: ignore[arg-type]
            bias=first_conv.bias is not None,
        )
    result: nn.Module = model
    return result
