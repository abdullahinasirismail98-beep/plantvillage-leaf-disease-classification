"""Model definitions for the Design course project.

Two models on the same task (plant disease classification, PlantVillage):
  1. MLPBaseline : plain fully-connected network on flattened pixels (baseline)
  2. SimpleCNN   : small convolutional network (the main model)
"""

import torch
import torch.nn as nn


class MLPBaseline(nn.Module):
    """2-hidden-layer MLP on flattened 128x128x3 inputs."""

    def __init__(self, num_classes: int = 38, hidden: tuple = (1024, 512), dropout: float = 0.3):
        super().__init__()
        in_dim = 128 * 128 * 3
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, hidden[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden[1], num_classes),
        )

    def forward(self, x):
        return self.net(x)


class ConvBlock(nn.Sequential):
    """Conv-BN-ReLU-MaxPool block used to build the CNN."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )


class SimpleCNN(nn.Sequential):
    """Compact CNN: 3 conv blocks + global average pooling + linear head.

    Depth/width are configurable so the report's architecture sweep can
    vary them under a parameter budget.
    """

    def __init__(self, num_classes: int = 38, channels: tuple = (32, 64, 128), dropout: float = 0.3):
        blocks, ch = [], 3
        for c in channels:
            blocks.append(ConvBlock(ch, c))
            ch = c
        blocks += [
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(ch, num_classes),
        ]
        super().__init__(*blocks)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    x = torch.randn(2, 3, 128, 128)
    for model in (MLPBaseline(), SimpleCNN()):
        print(type(model).__name__, "params:", count_parameters(model), "out:", model(x).shape)