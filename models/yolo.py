import torch.nn as nn
from models.backbone import Backbone
from models.neck import Neck
from models.head import DetectHead


class YOLOv8(nn.Module):
    """Complete YOLOv8n architecture (Backbone + Neck + Decoupled Head)."""

    def __init__(self, nc=80, reg_max=16):
        super().__init__()
        self.backbone = Backbone(in_channels=3)
        self.neck = Neck()
        self.head = DetectHead(nc=nc, reg_max=reg_max, ch=(64, 128, 256))

    def forward(self, x):
        features = self.backbone(x)
        fused = self.neck(features)
        return self.head(fused)