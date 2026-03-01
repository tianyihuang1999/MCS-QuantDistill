"""
Tiny CNN for sensitive content recognition (Section 3.1.1).
Uses depthwise separable convolution to minimize parameters and compute.
Classes: face, screen, ID, non-sensitive.
"""
import torch
import torch.nn as nn
from typing import Optional


class DepthwiseSeparableConv2d(nn.Module):
    """Depthwise separable convolution: depthwise conv + pointwise 1x1 conv."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
    ):
        super().__init__()
        padding = padding if padding is not None else kernel_size // 2
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class TinyCNN(nn.Module):
    """
    Lightweight CNN for image sensitive content recognition.
    f_TinyCNN(X; W) -> logits, y_pred = Softmax(logits).
    """

    def __init__(
        self,
        num_classes: int = 4,  # face, screen, ID, non-sensitive
        in_channels: int = 3,
        base_channels: int = 32,
        num_blocks: int = 4,
        input_size: int = 224,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.input_size = input_size

        layers = []
        c = in_channels
        for i in range(num_blocks):
            out_c = base_channels * (2 ** min(i, 2))  # 32, 64, 128, 128
            layers.append(
                DepthwiseSeparableConv2d(c, out_c, kernel_size=3, stride=2 if i == 0 else 1)
            )
            layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU(inplace=True))
            c = out_c

        self.features = nn.Sequential(*layers)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, H, W)
        x = self.features(x)
        x = self.classifier(x)
        return x  # logits

    def get_logits_and_probs(self, x: torch.Tensor):
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=-1)
        return logits, probs
