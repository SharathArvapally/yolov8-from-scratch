import sys
from pathlib import Path

# Allow importing from project root when running directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from models.backbone import Backbone


def test_backbone_shapes():
    model = Backbone()
    dummy_input = torch.randn(2, 3, 640, 640)
    p3, p4, p5 = model(dummy_input)

    assert p3.shape == (2, 64, 80, 80), f"Expected (2, 64, 80, 80), got {p3.shape}"
    assert p4.shape == (2, 128, 40, 40), f"Expected (2, 128, 40, 40), got {p4.shape}"
    assert p5.shape == (2, 256, 20, 20), f"Expected (2, 256, 20, 20), got {p5.shape}"
    print("All Day 1 Backbone shape assertions passed!")
    print(f"P3: {p3.shape}, P4: {p4.shape}, P5: {p5.shape}")


if __name__ == "__main__":
    test_backbone_shapes()