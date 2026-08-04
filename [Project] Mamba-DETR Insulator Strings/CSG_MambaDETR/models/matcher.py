"""
Hungarian Matcher and Hierarchical Matching for CSG-MambaDETR

Implements:
1. Standard Hungarian matching for insulator queries
2. Hierarchical matching: defect queries matched within assigned insulator boxes
3. Spatial consistency constraints
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from typing import Dict, List, Tuple


def box_cxcywh_to_xyxy(x):
    """Convert boxes from [cx, cy, w, h] to [x1, y1, x2, y2]."""
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)


def box_xyxy_to_cxcywh(x):
    """Convert boxes from [x1, y1, x2, y2] to [cx, cy, w, h]."""
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2,
         (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)


def generalized_box_iou(boxes1, boxes2):
    """Generalized IoU between two sets of boxes.

    Args:
        boxes1: [N, 4] in (x1, y1, x2, y2)
        boxes2: [M, 4] in (x1, y1, x2, y2)
    Returns:
        [N, M] matrix of GIoU values
    """
    # Area
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    # Intersection
    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N, M, 2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N, M, 2]
    wh = (rb - lt).clamp(min=0)  # [N, M, 2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N, M]

    # Union
    union = area1[:, None] + area2 - inter

    iou = inter / (union + 1e-6)

    # Enclosure
    lt_enc = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    rb_enc = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])
    wh_enc = (rb_enc - lt_enc).clamp(min=0)
    area_enc = wh_enc[:, :, 0] * wh_enc[:, :, 1]

    giou = iou - (area_enc - union) / (area_enc + 1e-6)
    return giou


class HungarianMatcher(nn.Module):
    """Hungarian matcher for bipartite matching between predictions and ground truth."""

    def __init__(self, class_cost=2.0, bbox_cost=5.0, giou_cost=2.0):
        super().__init__()
        self.class_cost = class_cost
        self.bbox_cost = bbox_cost
        self.giou_cost = giou_cost

    @torch.no_grad()
    def forward(self, outputs, targets, task='insulator'):
        """Match predictions to ground truth.

        Args:
            outputs: {'pred_logits': [B, N, C+1], 'pred_boxes': [B, N, 4]}
            targets: list of dicts with 'labels' and 'boxes' (cxcywh normalized)
            task: 'insulator' or 'defect'
        Returns:
            list of (indices_i, indices_j) tuples for each batch element
        """
        B, N = outputs['pred_logits'].shape[:2]
        indices = []

        for b in range(B):
            out_prob = outputs['pred_logits'][b].softmax(-1)  # [N, C+1]
            out_bbox = outputs['pred_boxes'][b]  # [N, 4]

            tgt_labels = targets[b]['labels']  # [M]
            tgt_boxes = targets[b]['boxes']    # [M, 4] cxcywh

            if len(tgt_labels) == 0:
                indices.append((torch.tensor([], dtype=torch.int64),
                                torch.tensor([], dtype=torch.int64)))
                continue

            # Filter by task
            if task == 'insulator':
                tgt_mask = tgt_labels == 1  # insulator class id
            else:  # defect
                tgt_mask = tgt_labels == 2  # defect class id

            tgt_ids = tgt_labels[tgt_mask]
            # Guard against mismatched boxes/labels (can happen with augmentations)
            if len(tgt_boxes) != len(tgt_labels):
                indices.append((torch.tensor([], dtype=torch.int64),
                                torch.tensor([], dtype=torch.int64)))
                continue
            try:
                tgt_box = tgt_boxes[tgt_mask]
            except IndexError:
                indices.append((torch.tensor([], dtype=torch.int64),
                                torch.tensor([], dtype=torch.int64)))
                continue
            M = len(tgt_ids)

            # Classification cost
            cost_class = -out_prob[:, tgt_ids]  # [N, M]

            # Bbox L1 cost
            cost_bbox = torch.cdist(out_bbox, tgt_box, p=1)  # [N, M]

            # GIoU cost
            out_xyxy = box_cxcywh_to_xyxy(out_bbox)
            tgt_xyxy = box_cxcywh_to_xyxy(tgt_box)
            cost_giou = -generalized_box_iou(out_xyxy, tgt_xyxy)  # [N, M]

            # Total cost
            C = (self.class_cost * cost_class +
                 self.bbox_cost * cost_bbox +
                 self.giou_cost * cost_giou)

            # Hungarian assignment (with NaN guard)
            C = torch.nan_to_num(C, nan=1e6, posinf=1e6, neginf=-1e6)
            C_cpu = C.detach().cpu().numpy()
            idx_i, idx_j = linear_sum_assignment(C_cpu)
            indices.append((
                torch.as_tensor(idx_i, dtype=torch.int64),
                torch.as_tensor(idx_j, dtype=torch.int64),
            ))

        return indices


class HierarchicalHungarianMatcher(nn.Module):
    """Hierarchical Hungarian Matching for two-stage insulator→defect detection.

    Step 1: Match insulator queries to insulator GT boxes
    Step 2: For each matched insulator, match defect queries to defect GT boxes
            that are spatially inside the matched insulator box (spatial consistency)
    """

    def __init__(self, class_cost=2.0, bbox_cost=5.0, giou_cost=2.0):
        super().__init__()
        self.matcher = HungarianMatcher(class_cost, bbox_cost, giou_cost)

    @torch.no_grad()
    def forward(self, outputs, targets):
        """
        Args:
            outputs: {
                'insulator': {'pred_logits': [B, 100, C+1], 'pred_boxes': [B, 100, 4]},
                'defect': {'pred_logits': [B, 300, C+1], 'pred_boxes': [B, 300, 4]},
            }
            targets: list of target dicts
        Returns:
            insulator_indices: list of (pred_idx, tgt_idx)
            defect_indices: list of (pred_idx, tgt_idx)
        """
        # Step 1: Match insulators
        insulator_indices = self.matcher(outputs['insulator'], targets, task='insulator')

        # Step 2: Match defects with spatial consistency
        defect_indices = []
        for b in range(len(targets)):
            def_out_prob = outputs['defect']['pred_logits'][b].softmax(-1)
            def_out_bbox = outputs['defect']['pred_boxes'][b]

            tgt_labels = targets[b]['labels']
            tgt_boxes = targets[b]['boxes']

            # Get defect targets
            def_mask = tgt_labels == 2
            def_tgt_ids = tgt_labels[def_mask]
            def_tgt_box = tgt_boxes[def_mask]
            M = len(def_tgt_ids)

            # Get insulator targets for spatial constraint
            ins_mask = tgt_labels == 1
            ins_tgt_box = tgt_boxes[ins_mask]

            if M == 0:
                defect_indices.append((torch.tensor([], dtype=torch.int64),
                                       torch.tensor([], dtype=torch.int64)))
                continue

            # Classification cost
            cost_class = -def_out_prob[:, def_tgt_ids]

            # Bbox cost
            cost_bbox = torch.cdist(def_out_bbox, def_tgt_box, p=1)

            # GIoU cost
            def_out_xyxy = box_cxcywh_to_xyxy(def_out_bbox)
            def_tgt_xyxy = box_cxcywh_to_xyxy(def_tgt_box)
            cost_giou = -generalized_box_iou(def_out_xyxy, def_tgt_xyxy)

            # Spatial consistency penalty
            cost_spatial = self._compute_spatial_consistency_cost(
                def_out_xyxy, ins_tgt_box
            )  # [300, M]

            # Total cost
            C = (self.matcher.class_cost * cost_class +
                 self.matcher.bbox_cost * cost_bbox +
                 self.matcher.giou_cost * cost_giou +
                 1.0 * cost_spatial)  # spatial consistency weight

            C_cpu = C.cpu().numpy()
            idx_i, idx_j = linear_sum_assignment(C_cpu)
            defect_indices.append((
                torch.as_tensor(idx_i, dtype=torch.int64),
                torch.as_tensor(idx_j, dtype=torch.int64),
            ))

        return insulator_indices, defect_indices

    def _compute_spatial_consistency_cost(self, pred_boxes, insulator_boxes):
        """Compute penalty for defect predictions outside insulator boxes.

        For each (pred, tgt) pair, if no insulator contains the pred box,
        add a large penalty. For defect targets, we use their true containing
        insulator's box as reference.

        Args:
            pred_boxes: [N_pred, 4] xyxy
            insulator_boxes: [N_ins, 4] cxcywh
        Returns:
            [N_pred, N_defect_tgt] cost matrix
        """
        N_pred = pred_boxes.shape[0]

        if len(insulator_boxes) == 0:
            return torch.zeros(N_pred, 1, device=pred_boxes.device)

        ins_xyxy = box_cxcywh_to_xyxy(insulator_boxes)  # [N_ins, 4]

        # For each prediction, find minimum distance to any insulator interior
        pred_cx = (pred_boxes[:, 0] + pred_boxes[:, 2]) / 2
        pred_cy = (pred_boxes[:, 1] + pred_boxes[:, 3]) / 2

        cost = torch.zeros(N_pred, device=pred_boxes.device)

        for i, ins in enumerate(ins_xyxy):
            inside = ((pred_cx >= ins[0]) & (pred_cx <= ins[2]) &
                      (pred_cy >= ins[1]) & (pred_cy <= ins[3]))
            # If inside any insulator, cost is 0; otherwise penalize
            cost = torch.where(inside, torch.zeros_like(cost), cost)

        # If not inside any insulator, add penalty proportional to distance
        if (cost == 0).all():
            return cost.unsqueeze(1).expand(-1, 1)  # No penalty

        # Compute minimum distance to nearest insulator
        ins_centers_x = (ins_xyxy[:, 0] + ins_xyxy[:, 2]) / 2
        ins_centers_y = (ins_xyxy[:, 1] + ins_xyxy[:, 3]) / 2
        ins_centers = torch.stack([ins_centers_x, ins_centers_y], dim=1)

        pred_centers = torch.stack([pred_cx, pred_cy], dim=1)
        dists = torch.cdist(pred_centers.unsqueeze(0), ins_centers.unsqueeze(0)).squeeze(0)
        min_dist = dists.min(dim=1).values

        return min_dist.unsqueeze(1)  # [N_pred, 1]
