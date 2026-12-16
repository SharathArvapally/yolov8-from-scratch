# YOLOv8n From Scratch (PyTorch)

A modular, pure-PyTorch implementation of **YOLOv8n** built from scratch without high-level wrappers.

## Architecture
- **Backbone (`models/backbone.py`):** CSPDarknet using `Conv` (Conv2d + BatchNorm + SiLU), `Bottleneck`, `C2f`, and `SPPF` outputting multi-scale features ($P_3, P_4, P_5$).
- **Neck (`models/neck.py`):** Top-down FPN + bottom-up PAN feature pyramid fusion.
- **Head (`models/head.py`):** Anchor-free decoupled detection head predicting $4 \times \text{reg\_max}$ distribution offsets and class logits.
- **Loss & Inference (`utils/loss.py`, `utils/nms.py`):** DFL box decoding, class-aware NMS, and CIoU + DFL + BCE detection loss.

## Quickstart
```bash
pip install torch torchvision
python tests/test_shapes.py
python train.py