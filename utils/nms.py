import torch
import torch.nn.functional as F
from torchvision.ops import nms


def make_anchors(feats, strides=(8, 16, 32), grid_cell_offset=0.5):
    """Generate anchor center points and stride tensors from feature maps."""
    anchor_points, stride_tensor = [], []
    dtype, device = feats[0].dtype, feats[0].device
    for i, stride in enumerate(strides):
        _, _, h, w = feats[i].shape
        sx = torch.arange(end=w, device=device, dtype=dtype) + grid_cell_offset
        sy = torch.arange(end=h, device=device, dtype=dtype) + grid_cell_offset
        sy, sx = torch.meshgrid(sy, sx, indexing="ij")
        anchor_points.append(torch.stack((sx, sy), -1).view(-1, 2))
        stride_tensor.append(torch.full((h * w, 1), stride, dtype=dtype, device=device))
    return torch.cat(anchor_points), torch.cat(stride_tensor)


def dist2bbox(distance, anchor_points, xywh=False, dim=-1):
    """Transform distance(ltrb) to box(xywh or xyxy)."""
    lt, rb = distance.chunk(2, dim)
    x1y1 = anchor_points - lt
    x2y2 = anchor_points + rb
    if xywh:
        c_xy = (x1y1 + x2y2) / 2
        wh = x2y2 - x1y1
        return torch.cat((c_xy, wh), dim)
    return torch.cat((x1y1, x2y2), dim)


def decode_predictions(preds, reg_max=16, strides=(8, 16, 32)):
    """Decode raw multi-scale head outputs into (B, N, 4 + nc) boxes in xyxy pixel coords."""
    anchor_points, stride_tensor = make_anchors(preds, strides)
    b = preds[0].shape[0]
    no = preds[0].shape[1]
    nc = no - 4 * reg_max

    # Flatten and concatenate across scales: (B, 8400, 4*reg_max + nc)
    flat_preds = torch.cat([p.view(b, no, -1) for p in preds], dim=-1).permute(0, 2, 1)
    box_dist, cls_logits = flat_preds.split((4 * reg_max, nc), dim=-1)

    # DFL expectation: softmax over reg_max bins -> dot product with [0, 1, ..., reg_max-1]
    proj = torch.arange(reg_max, dtype=box_dist.dtype, device=box_dist.device)
    box_dist = F.softmax(box_dist.view(b, -1, 4, reg_max), dim=-1) @ proj

    # Scale from grid units to image pixel coordinates
    pred_boxes = dist2bbox(box_dist, anchor_points.unsqueeze(0), xywh=False) * stride_tensor.unsqueeze(0)
    return pred_boxes, cls_logits, anchor_points, stride_tensor


def non_max_suppression(pred_boxes, cls_logits, conf_thres=0.25, iou_thres=0.45):
    """Apply confidence thresholding and class-aware NMS per image in batch."""
    scores = cls_logits.sigmoid()
    results = []

    for b in range(pred_boxes.shape[0]):
        max_scores, class_ids = scores[b].max(dim=-1)
        keep_mask = max_scores > conf_thres

        boxes = pred_boxes[b][keep_mask]
        confs = max_scores[keep_mask]
        cls_ids = class_ids[keep_mask]

        if boxes.numel() == 0:
            results.append(torch.zeros((0, 6), device=pred_boxes.device))
            continue

        # Offset boxes by class_id so NMS only suppresses same-class overlaps
        max_wh = 7680
        offsets = cls_ids.float().unsqueeze(1) * max_wh
        keep_indices = nms(boxes + offsets, confs, iou_thres)

        detections = torch.cat(
            [boxes[keep_indices], confs[keep_indices].unsqueeze(1), cls_ids[keep_indices].float().unsqueeze(1)],
            dim=1,
        )
        results.append(detections)

    return results