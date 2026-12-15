import torch
import torch.nn as nn
from models.blocks import Conv


class DetectHead(nn.Module):
    """YOLOv8 Anchor-Free Decoupled Detection Head."""

    def __init__(self, nc=80, reg_max=16, ch=(64, 128, 256)):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)  # Number of detection layers (3: P3, P4, P5)
        self.reg_max = reg_max
        self.no = nc + reg_max * 4  # Outputs per anchor point

        c2 = max((16, ch[0] // 4, reg_max * 4))
        c3 = max(ch[0], min(self.nc, 100))

        # Bounding box regression branch (outputs 4 * reg_max per scale)
        self.cv2 = nn.ModuleList(
            nn.Sequential(
                Conv(x, c2, 3),
                Conv(c2, c2, 3),
                nn.Conv2d(c2, 4 * reg_max, 1),
            )
            for x in ch
        )

        # Classification branch (outputs nc logits per scale)
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                Conv(x, c3, 3),
                Conv(c3, c3, 3),
                nn.Conv2d(c3, nc, 1),
            )
            for x in ch
        )

    def forward(self, x):
        # x is a list/tuple of [N3, N4, N5]
        outputs = []
        for i in range(self.nl):
            box_out = self.cv2[i](x[i])
            cls_out = self.cv3[i](x[i])
            outputs.append(torch.cat((box_out, cls_out), dim=1))
        return outputs