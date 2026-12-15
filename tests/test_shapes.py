import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from models.backbone import Backbone
from models.yolo import YOLOv8


def test_backbone_shapes():
    model = Backbone()
    dummy_input = torch.randn(2, 3, 640, 640)
    p3, p4, p5 = model(dummy_input)

    assert p3.shape == (2, 64, 80, 80), f"Expected (2, 64, 80, 80), got {p3.shape}"
    assert p4.shape == (2, 128, 40, 40), f"Expected (2, 128, 40, 40), got {p4.shape}"
    assert p5.shape == (2, 256, 20, 20), f"Expected (2, 256, 20, 20), got {p5.shape}"
    print("Day 1 Backbone shape assertions passed!")


def test_full_yolo_shapes():
    model = YOLOv8(nc=80, reg_max=16)
    dummy_input = torch.randn(2, 3, 640, 640)
    preds = model(dummy_input)

    # Each scale outputs (batch, 4*reg_max + nc, H, W) -> (2, 144, H, W)
    expected_shapes = [
        (2, 144, 80, 80),
        (2, 144, 40, 40),
        (2, 144, 20, 20),
    ]
    assert len(preds) == 3
    for pred, expected in zip(preds, expected_shapes):
        assert pred.shape == expected, f"Expected {expected}, got {pred.shape}"

    total_params = sum(p.numel() for p in model.parameters())
    print("Day 2 Full YOLOv8 forward pass passed!")
    print(f"Total parameters: {total_params:,}")


if __name__ == "__main__":
    test_backbone_shapes()
    test_full_yolo_shapes()