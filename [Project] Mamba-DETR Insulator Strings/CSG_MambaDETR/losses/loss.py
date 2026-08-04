"""
Loss Functions for CSG-MambaDETR

- Focal Loss for classification
- L1 Loss + GIoU Loss for bounding box regression
- Spatial consistency constraint loss
- Auxiliary denoising loss (CDN from DINO)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List


def sigmoid_focal_loss(inputs, targets, alpha=0.25, gamma=2.0, reduction='mean'):
    """Sigmoid Focal Loss for multi-class classification.

    Args:
        inputs: [N, C] logits
        targets: [N] class indices or [N, C] one-hot
        alpha: focal loss alpha
        gamma: focal loss gamma
    """
    if targets.dim() == 1:
        # Convert to one-hot
        num_classes = inputs.shape[-1]
        targets_onehot = F.one_hot(targets, num_classes=num_classes).float()
    else:
        targets_onehot = targets.float()

    p = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets_onehot, reduction='none')
    p_t = p * targets_onehot + (1 - p) * (1 - targets_onehot)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets_onehot + (1 - alpha) * (1 - targets_onehot)
        loss = alpha_t * loss

    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    return loss


def generalized_box_iou_loss(boxes1, boxes2):
    """Compute GIoU loss between boxes.

    Args:
        boxes1, boxes2: [N, 4] in (x1, y1, x2, y2)
    Returns:
        scalar loss
    """
    # Area
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    # Intersection
    lt = torch.max(boxes1[:, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, 0] * wh[:, 1]

    # Union
    union = area1 + area2 - inter
    iou = inter / (union + 1e-6)

    # Enclosure
    lt_enc = torch.min(boxes1[:, :2], boxes2[:, :2])
    rb_enc = torch.max(boxes1[:, 2:], boxes2[:, 2:])
    wh_enc = (rb_enc - lt_enc).clamp(min=0)
    area_enc = wh_enc[:, 0] * wh_enc[:, 1]

    giou = iou - (area_enc - union) / (area_enc + 1e-6)
    return (1 - giou).mean()


def box_cxcywh_to_xyxy(x):
    """[cx, cy, w, h] → [x1, y1, x2, y2]."""
    x_c, y_c, w, h = x.unbind(-1)
    return torch.stack([x_c - 0.5 * w, y_c - 0.5 * h,
                        x_c + 0.5 * w, y_c + 0.5 * h], dim=-1)


class SetCriterion(nn.Module):
    """Combined loss criterion for CSG-MambaDETR.

    Loss = λ_cls * focal_loss + λ_L1 * L1_loss + λ_giou * GIoU_loss
            + λ_con * spatial_consistency_loss
    """

    def __init__(self,
                 num_classes=2,
                 cls_weight=2.0,
                 l1_weight=5.0,
                 giou_weight=2.0,
                 consistency_weight=2.5,
                 focal_alpha=0.25,
                 focal_gamma=2.0):
        super().__init__()
        self.num_classes = num_classes
        self.cls_weight = cls_weight
        self.l1_weight = l1_weight
        self.giou_weight = giou_weight
        self.consistency_weight = consistency_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

    def loss_labels(self, outputs, targets, indices, num_boxes, log=False):
        """Classification loss (Focal Loss)."""
        if len(indices) == 0:
            return {'loss_ce': torch.tensor(0.0, device=outputs['pred_logits'].device)}

        src_logits = outputs['pred_logits']
        idx = self._get_src_permutation_idx(indices)

        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes_o = torch.cat([t['labels'][J] for t, (_, J) in zip(outputs.get('targets', []), indices)])
        if len(target_classes_o) > 0:
            target_classes[idx] = target_classes_o

        # Focal loss on class logits (excluding "no object" for matched)
        src_logits_matched = src_logits[idx]
        target_matched = target_classes[idx]
        if len(target_matched) > 0:
            loss_ce = sigmoid_focal_loss(
                src_logits_matched, target_matched,
                alpha=self.focal_alpha, gamma=self.focal_gamma
            )
        else:
            loss_ce = torch.tensor(0.0, device=src_logits.device)

        losses = {'loss_ce': loss_ce}
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """Bounding box regression loss (L1 + GIoU)."""
        if len(indices) == 0:
            return {'loss_bbox': torch.tensor(0.0, device=outputs['pred_boxes'].device),
                    'loss_giou': torch.tensor(0.0, device=outputs['pred_boxes'].device)}

        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        # L1 loss
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')
        losses = {'loss_bbox': loss_bbox.sum() / max(num_boxes, 1)}

        # GIoU loss
        src_xyxy = box_cxcywh_to_xyxy(src_boxes)
        tgt_xyxy = box_cxcywh_to_xyxy(target_boxes)
        loss_giou = generalized_box_iou_loss(src_xyxy, tgt_xyxy)
        losses['loss_giou'] = loss_giou

        return losses

    def loss_spatial_consistency(self, outputs, targets, insulator_indices,
                                  defect_indices, num_defect_boxes):
        """Spatial consistency constraint: defect boxes must be inside insulator boxes.

        Penalizes defect predictions whose center lies outside any insulator box.
        """
        if len(defect_indices) == 0:
            return {'loss_consistency': torch.tensor(0.0, device=outputs['defect']['pred_boxes'].device)}

        device = outputs['defect']['pred_boxes'].device
        B = len(targets)

        total_loss = torch.tensor(0.0, device=device)
        total_count = 0

        for b in range(B):
            def_indices = defect_indices[b]
            if len(def_indices[0]) == 0:
                continue

            def_pred_boxes = outputs['defect']['pred_boxes'][b][def_indices[0]]
            def_pred_xyxy = box_cxcywh_to_xyxy(def_pred_boxes)

            # Get insulator target boxes for this image
            tgt_labels = targets[b]['labels']
            ins_tgt_mask = tgt_labels == 1
            ins_tgt_boxes = targets[b]['boxes'][ins_tgt_mask]

            if len(ins_tgt_boxes) == 0:
                continue

            ins_tgt_xyxy = box_cxcywh_to_xyxy(ins_tgt_boxes)

            for def_box_xyxy in def_pred_xyxy:
                def_cx = (def_box_xyxy[0] + def_box_xyxy[2]) / 2
                def_cy = (def_box_xyxy[1] + def_box_xyxy[3]) / 2

                # Check if inside any insulator
                inside = ((def_cx >= ins_tgt_xyxy[:, 0]) &
                          (def_cx <= ins_tgt_xyxy[:, 2]) &
                          (def_cy >= ins_tgt_xyxy[:, 1]) &
                          (def_cy <= ins_tgt_xyxy[:, 3]))

                if not inside.any():
                    # Penalize: distance to nearest insulator center
                    ins_cx = (ins_tgt_xyxy[:, 0] + ins_tgt_xyxy[:, 2]) / 2
                    ins_cy = (ins_tgt_xyxy[:, 1] + ins_tgt_xyxy[:, 3]) / 2
                    dist = torch.sqrt((def_cx - ins_cx) ** 2 + (def_cy - ins_cy) ** 2)
                    total_loss += dist.min()
                    total_count += 1

        if total_count > 0:
            return {'loss_consistency': total_loss / total_count}
        return {'loss_consistency': torch.tensor(0.0, device=device)}

    def _get_src_permutation_idx(self, indices):
        """Convert match indices to source permutation indices."""
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def forward(self, outputs, targets, insulator_indices, defect_indices):
        """Compute all losses.

        Args:
            outputs: {
                'insulator': {'pred_logits', 'pred_boxes'},
                'defect': {'pred_logits', 'pred_boxes'},
            }
            targets: list of target dicts
            insulator_indices: matching indices for insulator
            defect_indices: matching indices for defect
        Returns:
            dict of losses
        """
        # Count boxes for normalization
        num_ins_boxes = sum(len(t['labels'][t['labels'] == 1]) for t in targets)
        num_def_boxes = sum(len(t['labels'][t['labels'] == 2]) for t in targets)

        losses = {}

        # Add targets to outputs for loss computation
        outputs['insulator']['targets'] = targets
        outputs['defect']['targets'] = targets

        # Insulator losses
        if num_ins_boxes > 0:
            ins_label_loss = self.loss_labels(
                outputs['insulator'], targets, insulator_indices, num_ins_boxes)
            ins_box_loss = self.loss_boxes(
                outputs['insulator'], targets, insulator_indices, num_ins_boxes)
            for k, v in ins_label_loss.items():
                losses[f'ins_{k}'] = self.cls_weight * v
            for k, v in ins_box_loss.items():
                w = self.l1_weight if 'bbox' in k else self.giou_weight
                losses[f'ins_{k}'] = w * v
        else:
            losses['ins_loss_ce'] = outputs['insulator']['pred_logits'].sum() * 0.0
            losses['ins_loss_bbox'] = outputs['insulator']['pred_logits'].sum() * 0.0
            losses['ins_loss_giou'] = outputs['insulator']['pred_logits'].sum() * 0.0

        # Defect losses
        if num_def_boxes > 0:
            def_label_loss = self.loss_labels(
                outputs['defect'], targets, defect_indices, num_def_boxes)
            def_box_loss = self.loss_boxes(
                outputs['defect'], targets, defect_indices, num_def_boxes)
            for k, v in def_label_loss.items():
                losses[f'def_{k}'] = self.cls_weight * v
            for k, v in def_box_loss.items():
                w = self.l1_weight if 'bbox' in k else self.giou_weight
                losses[f'def_{k}'] = w * v
        else:
            losses['def_loss_ce'] = outputs['defect']['pred_logits'].sum() * 0.0
            losses['def_loss_bbox'] = outputs['defect']['pred_logits'].sum() * 0.0
            losses['def_loss_giou'] = outputs['defect']['pred_logits'].sum() * 0.0

        # Spatial consistency loss
        cons_loss = self.loss_spatial_consistency(
            outputs, targets, insulator_indices, defect_indices, num_def_boxes)
        for k, v in cons_loss.items():
            losses[k] = self.consistency_weight * v

        # Total loss
        losses['loss_total'] = sum(v for v in losses.values())

        return losses
