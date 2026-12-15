import torch.nn as nn
from models.blocks import Conv, C2f, SPPF


class Backbone(nn.Module):
    """YOLOv8n CSPDarknet Backbone outputting P3, P4, P5 feature maps."""

    def __init__(self, in_channels=3):
        super().__init__()
        # Stem: 640x640 -> 320x320
        self.stem = Conv(in_channels, 16, k=3, s=2)

        # Stage 1: 320x320 -> 160x160
        self.stage1 = nn.Sequential(
            Conv(16, 32, k=3, s=2),
            C2f(32, 32, n=1, shortcut=True),
        )

        # Stage 2 (P3): 160x160 -> 80x80
        self.stage2 = nn.Sequential(
            Conv(32, 64, k=3, s=2),
            C2f(64, 64, n=2, shortcut=True),
        )

        # Stage 3 (P4): 80x80 -> 40x40
        self.stage3 = nn.Sequential(
            Conv(64, 128, k=3, s=2),
            C2f(128, 128, n=2, shortcut=True),
        )

        # Stage 4 (P5): 40x40 -> 20x20
        self.stage4 = nn.Sequential(
            Conv(128, 256, k=3, s=2),
            C2f(256, 256, n=1, shortcut=True),
            SPPF(256, 256, k=5),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        p3 = self.stage2(x)
        p4 = self.stage3(p3)
        p5 = self.stage4(p4)
        return p3, p4, p5