import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.nms import decode_predictions


def bbox_ciou(box1, box2, eps=1e-7):
    """Compute Complete IoU (CIoU) between aligned box tensors (N, 4) in xyxy format."""
    b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
    b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
    w1, h1 = b1_x2 - b1_x1, (b1_y2 - b1_y1).clamp(eps)
    w2, h2 = b2_x2 - b2_x1, (b2_y2 - b2_y1).clamp(eps)

    inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp(0) * (
        b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)
    ).clamp(0)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)
    ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)
    c2 = cw**2 + ch**2 + eps
    rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 + (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4

    v = (4 / math.pi**2) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)).pow(2)
    with torch.no_grad():
        alpha = v / (v - iou + (1 + eps))
    return iou - (rho2 / c2 + v * alpha)


class YOLOv8Loss(nn.Module):
    """CIoU + DFL + BCE detection loss for YOLOv8."""

    def __init__(self, nc=80, reg_max=16, box_gain=7.5, cls_gain=0.5, dfl_gain=1.5):
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max
        self.box_gain = box_gain
        self.cls_gain = cls_gain
        self.dfl_gain = dfl_gain
        self.bce = nn.BCEWithLogitsLoss(reduction="sum")

    def _df_loss(self, pred_dist, target):
        """Distribution Focal Loss on continuous target offsets in [0, reg_max - 1)."""
        target = target.clamp(0, self.reg_max - 1 - 1e-4)
        tl = target.long()
        tr = tl + 1
        wl = tr.float() - target
        wr = 1.0 - wl
        loss = (
            F.cross_entropy(pred_dist.view(-1, self.reg_max), tl.view(-1), reduction="none").view(tl.shape) * wl
            + F.cross_entropy(pred_dist.view(-1, self.reg_max), tr.view(-1), reduction="none").view(tl.shape) * wr
        )
        return loss.mean(-1, keepdim=True)

    def forward(self, preds, targets):
        """
        preds: list of 3 scale tensors from YOLOv8
        targets: tensor of shape (M, 6) -> [batch_idx, class_id, x1, y1, x2, y2] in pixel coords
        """
        pred_boxes, cls_logits, anchor_points, stride_tensor = decode_predictions(preds, self.reg_max)
        b, num_anchors, _ = cls_logits.shape
        device = cls_logits.device

        no = preds[0].shape[1]
        raw_flat = torch.cat([p.view(b, no, -1) for p in preds], dim=-1).permute(0, 2, 1)
        raw_box_dist, _ = raw_flat.split((4 * self.reg_max, self.nc), dim=-1)
        raw_box_dist = raw_box_dist.view(b, num_anchors, 4, self.reg_max)

        target_cls = torch.zeros_like(cls_logits)
        fg_mask = torch.zeros((b, num_anchors), dtype=torch.bool, device=device)
        target_bboxes = torch.zeros_like(pred_boxes)

        # Assign ground-truth boxes to anchor points falling inside each box
        anc_xy = anchor_points * stride_tensor
        for batch_idx in range(b):
            gt = targets[targets[:, 0] == batch_idx]
            if gt.numel() == 0:
                continue
            gt_cls = gt[:, 1].long()
            gt_boxes = gt[:, 2:6]  # (G, 4)

            # Check which anchors lie inside which GT boxes: (N, G)
            lt = anc_xy.unsqueeze(1) - gt_boxes[:, :2].unsqueeze(0)
            rb = gt_boxes[:, 2:].unsqueeze(0) - anc_xy.unsqueeze(1)
            in_box = torch.cat([lt, rb], dim=-1).amin(dim=-1) > 0

            # If an anchor falls inside multiple boxes, pick the smallest-area box
            areas = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
            areas_matrix = torch.where(in_box, areas.unsqueeze(0), torch.full_like(in_box, 1e9, dtype=torch.float))
            min_area, matched_gt_idx = areas_matrix.min(dim=1)
            matched_mask = min_area < 1e9

            fg_mask[batch_idx] = matched_mask
            target_bboxes[batch_idx, matched_mask] = gt_boxes[matched_gt_idx[matched_mask]]
            target_cls[batch_idx, matched_mask, gt_cls[matched_gt_idx[matched_mask]]] = 1.0

        num_pos = max(fg_mask.sum().item(), 1)
        loss_cls = self.bce(cls_logits, target_cls) / num_pos

        if fg_mask.sum() > 0:
            pos_pred_boxes = pred_boxes[fg_mask]
            pos_target_boxes = target_bboxes[fg_mask]
            ciou = bbox_ciou(pos_pred_boxes, pos_target_boxes)
            loss_box = (1.0 - ciou).mean()

            # Compute target ltrb distances in grid units for DFL
            pos_anc = anchor_points.unsqueeze(0).expand(b, -1, -1)[fg_mask]
            pos_stride = stride_tensor.unsqueeze(0).expand(b, -1, -1)[fg_mask]
            target_lt = pos_anc - (pos_target_boxes[:, :2] / pos_stride)
            target_rb = (pos_target_boxes[:, 2:] / pos_stride) - pos_anc
            target_ltrb = torch.cat([target_lt, target_rb], dim=-1)
            loss_dfl = self._df_loss(raw_box_dist[fg_mask], target_ltrb).mean()
        else:
            loss_box = torch.tensor(0.0, device=device)
            loss_dfl = torch.tensor(0.0, device=device)

        total_loss = self.box_gain * loss_box + self.cls_gain * loss_cls + self.dfl_gain * loss_dfl
        return total_loss, {"box": loss_box.item(), "cls": loss_cls.item(), "dfl": loss_dfl.item()}