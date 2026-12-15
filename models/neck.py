import torch
import torch.nn as nn
from models.blocks import Conv, C2f


class Neck(nn.Module):
    """YOLOv8n FPN + PAN Neck for multi-scale feature fusion."""

    def __init__(self):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        # Top-down FPN path
        # Concat(upsample(P5: 256), P4: 128) -> 384 channels -> C2f -> 128
        self.c2f_td1 = C2f(256 + 128, 128, n=1, shortcut=False)
        # Concat(upsample(P4_td: 128), P3: 64) -> 192 channels -> C2f -> 64 (Output N3)
        self.c2f_td2 = C2f(128 + 64, 64, n=1, shortcut=False)

        # Bottom-up PAN path
        # Downsample N3 (64) -> 64, Concat with P4_td (128) -> 192 -> C2f -> 128 (Output N4)
        self.down1 = Conv(64, 64, k=3, s=2)
        self.c2f_bu1 = C2f(64 + 128, 128, n=1, shortcut=False)

        # Downsample N4 (128) -> 128, Concat with P5 (256) -> 384 -> C2f -> 256 (Output N5)
        self.down2 = Conv(128, 128, k=3, s=2)
        self.c2f_bu2 = C2f(128 + 256, 256, n=1, shortcut=False)

    def forward(self, features):
        p3, p4, p5 = features

        # Top-down
        p4_td = self.c2f_td1(torch.cat([self.upsample(p5), p4], dim=1))
        n3 = self.c2f_td2(torch.cat([self.upsample(p4_td), p3], dim=1))

        # Bottom-up
        n4 = self.c2f_bu1(torch.cat([self.down1(n3), p4_td], dim=1))
        n5 = self.c2f_bu2(torch.cat([self.down2(n4), p5], dim=1))

        return n3, n4, n5