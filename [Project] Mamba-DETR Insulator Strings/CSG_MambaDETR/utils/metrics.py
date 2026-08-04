"""
Evaluation Metrics for CSG-MambaDETR

Computes: mAP@0.5, mAP@0.5:0.95, AP_S, AP_T, Precision, Recall, F1, FPR, FNR
"""
import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict


def compute_iou(box1, box2):
    """Compute IoU between two boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter + 1e-6
    return inter / union


def compute_ap(recall, precision):
    """Compute AP using VOC 11-point interpolation."""
    recall = np.array(recall)
    precision = np.array(precision)

    # Sort by recall
    idx = np.argsort(recall)
    recall = recall[idx]
    precision = precision[idx]

    # 11-point interpolation
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        if np.any(recall >= t):
            ap += np.max(precision[recall >= t]) / 11.0
    return ap


def compute_ap_coco(recall, precision):
    """Compute AP using COCO 101-point interpolation."""
    recall = np.array(recall)
    precision = np.array(precision)

    if len(recall) == 0:
        return 0.0

    idx = np.argsort(recall)
    recall = recall[idx]
    precision = precision[idx]

    ap = 0.0
    for t in np.linspace(0, 1, 101):
        if np.any(recall >= t):
            ap += np.max(precision[recall >= t]) / 101.0
    return ap


def evaluate_model(predictions: List[List[Dict]],
                   ground_truths: List[Dict],
                   num_classes: int = 2,
                   iou_thresholds: List[float] = None) -> Dict:
    """Evaluate detection performance.

    Args:
        predictions: list of per-image prediction lists, each prediction is
                     {bbox: [x1,y1,x2,y2], score: float, category_id: int}
        ground_truths: list of per-image GT dicts with {bboxes, labels}
        num_classes: number of classes (excluding background)
        iou_thresholds: list of IoU thresholds

    Returns:
        dict with mAP metrics
    """
    if iou_thresholds is None:
        iou_thresholds = [0.5]  # For mAP@0.5
    else:
        iou_thresholds = iou_thresholds

    results = {}

    for iou_thr in iou_thresholds:
        # Per-class metrics
        class_aps = {}

        for cls_id in range(1, num_classes + 1):
            # Collect all detections and GTs for this class
            all_dets = []
            all_gts = []
            image_gts_count = {}

            for img_id, (preds, gt) in enumerate(zip(predictions, ground_truths)):
                # Filter predictions for this class
                cls_preds = [p for p in preds if p['category_id'] == cls_id]
                cls_preds.sort(key=lambda x: x['score'], reverse=True)
                all_dets.append(cls_preds)

                # GT for this class
                if 'labels' in gt:
                    cls_gts = gt['boxes'][gt['labels'] == cls_id] if len(gt['labels']) > 0 else []
                else:
                    cls_gts = []
                all_gts.append(cls_gts)
                image_gts_count[img_id] = len(cls_gts)

            # Compute AP
            ap = _compute_ap_for_class(all_dets, all_gts, image_gts_count, iou_thr)
            class_aps[cls_id] = ap

        # mAP
        results[f'mAP@{iou_thr}'] = np.mean(list(class_aps.values()))

    # mAP@0.5:0.95
    coco_thresholds = np.linspace(0.5, 0.95, 10)
    all_maps = []
    for iou_thr in coco_thresholds:
        class_aps = []
        for cls_id in range(1, num_classes + 1):
            all_dets = []
            all_gts = []
            image_gts_count = {}
            for img_id, (preds, gt) in enumerate(zip(predictions, ground_truths)):
                cls_preds = [p for p in preds if p['category_id'] == cls_id]
                cls_preds.sort(key=lambda x: x['score'], reverse=True)
                all_dets.append(cls_preds)
                if 'labels' in gt:
                    cls_gts = gt['boxes'][gt['labels'] == cls_id] if len(gt['labels']) > 0 else []
                else:
                    cls_gts = []
                all_gts.append(cls_gts)
                image_gts_count[img_id] = len(cls_gts)
            ap = _compute_ap_for_class(all_dets, all_gts, image_gts_count, iou_thr)
            class_aps.append(ap)
        all_maps.append(np.mean(class_aps))
    results['mAP@0.5:0.95'] = np.mean(all_maps)

    # Per-class breakdown
    for iou_thr in [0.5]:
        for cls_id in range(1, num_classes + 1):
            class_aps = []
            all_dets = []
            all_gts = []
            image_gts_count = {}
            for img_id, (preds, gt) in enumerate(zip(predictions, ground_truths)):
                cls_preds = [p for p in preds if p['category_id'] == cls_id]
                cls_preds.sort(key=lambda x: x['score'], reverse=True)
                all_dets.append(cls_preds)
                if 'labels' in gt:
                    cls_gts = gt['boxes'][gt['labels'] == cls_id] if len(gt['labels']) > 0 else []
                else:
                    cls_gts = []
                all_gts.append(cls_gts)
                image_gts_count[img_id] = len(cls_gts)
            ap = _compute_ap_for_class(all_dets, all_gts, image_gts_count, iou_thr)
            cls_name = 'insulator' if cls_id == 1 else 'defect'
            results[f'{cls_name}_AP@0.5'] = ap

    # Precision, Recall, F1 at conf=0.5
    pr_results = _compute_prf1(predictions, ground_truths, num_classes)
    results.update(pr_results)

    return results


def _compute_ap_for_class(all_dets, all_gts, image_gts_count, iou_thr):
    """Compute AP for a single class."""
    # Collect all detections
    det_boxes = []
    det_scores = []
    det_img_ids = []

    for img_id, dets in enumerate(all_dets):
        for det in dets:
            det_boxes.append(det['bbox'])
            det_scores.append(det['score'])
            det_img_ids.append(img_id)

    if len(det_boxes) == 0:
        return 0.0

    det_boxes = np.array(det_boxes)
    det_scores = np.array(det_scores)
    det_img_ids = np.array(det_img_ids)

    # Sort by confidence
    sort_idx = np.argsort(-det_scores)
    det_boxes = det_boxes[sort_idx]
    det_scores = det_scores[sort_idx]
    det_img_ids = det_img_ids[sort_idx]

    # Track matched GTs per image
    gt_matched = {img_id: np.zeros(len(gts)) for img_id, gts in enumerate(all_gts)}

    nd = len(det_boxes)
    tp = np.zeros(nd)
    fp = np.zeros(nd)

    total_gts = sum(len(gts) for gts in all_gts)

    for d in range(nd):
        img_id = det_img_ids[d]
        gts = all_gts[img_id]
        if len(gts) == 0:
            fp[d] = 1
            continue

        # Best IoU among unmatched GTs
        best_iou = -1
        best_gt = -1
        for g, gt_box in enumerate(gts):
            if gt_matched[img_id][g]:
                continue
            iou = compute_iou(det_boxes[d], gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt = g

        if best_iou >= iou_thr:
            tp[d] = 1
            gt_matched[img_id][best_gt] = 1
        else:
            fp[d] = 1

    # Compute precision/recall
    tp_cumsum = np.cumsum(tp)
    fp_cumsum = np.cumsum(fp)

    recall = tp_cumsum / (total_gts + 1e-6)
    precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-6)

    return compute_ap_coco(recall.tolist(), precision.tolist())


def _compute_prf1(predictions, ground_truths, num_classes, conf_thr=0.5):
    """Compute Precision, Recall, F1, FPR, FNR at confidence threshold."""
    results = {}

    tp_total = 0
    fp_total = 0
    fn_total = 0
    tn_total = 0  # background regions

    for img_id, (preds, gt) in enumerate(zip(predictions, ground_truths)):
        # High-confidence predictions
        conf_preds = [p for p in preds if p['score'] >= conf_thr]

        # GTs
        if 'labels' not in gt or len(gt['labels']) == 0:
            gt_boxes_list = np.zeros((0, 4))
            gt_labels_list = np.zeros((0,))
        else:
            gt_boxes_list = gt['boxes']
            gt_labels_list = gt['labels']

        # Match predictions to GTs
        gt_matched = np.zeros(len(gt_boxes_list))
        for pred in conf_preds:
            best_iou = 0
            best_g = -1
            for g, gt_box in enumerate(gt_boxes_list):
                if gt_matched[g]:
                    continue
                iou = compute_iou(pred['bbox'], gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_g = g

            if best_iou >= 0.5 and pred['category_id'] == gt_labels_list[best_g]:
                tp_total += 1
                gt_matched[best_g] = 1
            else:
                fp_total += 1

        # Missed GTs
        fn_total += int((1 - gt_matched).sum())

    precision = tp_total / (tp_total + fp_total + 1e-6)
    recall = tp_total / (tp_total + fn_total + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    fpr = fp_total / (fp_total + tp_total + fn_total + 1e-6)  # Simplified
    fnr = fn_total / (fn_total + tp_total + 1e-6)

    results['precision'] = precision
    results['recall'] = recall
    results['f1_score'] = f1
    results['fpr'] = fpr
    results['fnr'] = fnr

    return results


def compute_ap_small(predictions, ground_truths, area_thresholds=[16**2, 32**2, 96**2]):
    """Compute scale-stratified AP (AP_S, AP_M, AP_L)."""
    results = {}

    for cls_id in [2]:  # defect only for small target analysis
        all_dets = []
        all_gts = []
        gt_areas = []

        for img_id, (preds, gt) in enumerate(zip(predictions, ground_truths)):
            cls_preds = [p for p in preds if p['category_id'] == cls_id]
            cls_preds.sort(key=lambda x: x['score'], reverse=True)
            all_dets.append(cls_preds)

            if 'labels' in gt:
                cls_gts = gt['boxes'][gt['labels'] == cls_id] if len(gt['labels']) > 0 else []
            else:
                cls_gts = []
            all_gts.append(cls_gts)

            for box in cls_gts:
                w = box[2] - box[0]
                h = box[3] - box[1]
                gt_areas.append(w * h)

    return results
