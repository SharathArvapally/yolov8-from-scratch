import torch
from models.yolo import YOLOv8
from utils.loss import YOLOv8Loss
from utils.nms import decode_predictions, non_max_suppression


def overfit_sanity_check():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running YOLOv8n overfit sanity check on: {device}")

    torch.manual_seed(42)
    model = YOLOv8(nc=3, reg_max=16).to(device)
    criterion = YOLOv8Loss(nc=3, reg_max=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    # Single synthetic image (1, 3, 640, 640) + 3 ground-truth boxes: [batch_idx, cls, x1, y1, x2, y2]
    dummy_img = torch.randn(1, 3, 640, 640, device=device)
    targets = torch.tensor(
        [
            [0, 0, 100.0, 120.0, 260.0, 300.0],
            [0, 1, 320.0, 200.0, 500.0, 440.0],
            [0, 2, 150.0, 420.0, 280.0, 580.0],
        ],
        device=device,
    )

    model.train()
    for step in range(1, 61):
        optimizer.zero_grad()
        preds = model(dummy_img)
        loss, components = criterion(preds, targets)
        loss.backward()
        optimizer.step()

        if step == 1 or step % 10 == 0:
            print(
                f"Step {step:02d}/60 | Total Loss: {loss.item():.4f} "
                f"(Box: {components['box']:.4f}, Cls: {components['cls']:.4f}, DFL: {components['dfl']:.4f})"
            )

    # Verify inference + NMS after overfitting
    model.eval()
    with torch.no_grad():
        preds = model(dummy_img)
        pred_boxes, cls_logits, _, _ = decode_predictions(preds, reg_max=16)
        detections = non_max_suppression(pred_boxes, cls_logits, conf_thres=0.5, iou_thres=0.45)[0]

    print(f"\nPost-overfit NMS detections ({len(detections)} boxes found):")
    for det in detections:
        x1, y1, x2, y2, conf, cls_id = det.tolist()
        print(f"  Class {int(cls_id)} | Conf: {conf:.2f} | Box: [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")


if __name__ == "__main__":
    overfit_sanity_check()