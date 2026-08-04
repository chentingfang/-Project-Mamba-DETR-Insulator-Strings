"""
Visualization utilities for CSG-MambaDETR
- Detection result visualization
- PR curves
- Feature map visualization
- Confidence calibration curves
"""
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from typing import Dict, List

# Class colors (BGR format for OpenCV)
CLASS_COLORS = {
    1: (0, 255, 0),    # insulator: green
    2: (0, 0, 255),    # defect: red
}

CLASS_NAMES = {
    1: 'insulator',
    2: 'defect',
}


def draw_detections(image: np.ndarray,
                    detections: List[Dict],
                    conf_threshold: float = 0.3,
                    line_width: int = 2) -> np.ndarray:
    """Draw detection boxes on image.

    Args:
        image: RGB numpy array [H, W, 3]
        detections: list of {bbox: [x1,y1,x2,y2], score, category_id}
        conf_threshold: minimum confidence to display
    Returns:
        annotated image (BGR for OpenCV saving)
    """
    img = image.copy()
    if img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)

    # Convert to BGR for OpenCV
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    for det in detections:
        if det['score'] < conf_threshold:
            continue

        bbox = [int(x) for x in det['bbox']]
        cls_id = det['category_id']
        score = det['score']
        color = CLASS_COLORS.get(cls_id, (255, 255, 0))
        name = CLASS_NAMES.get(cls_id, 'unknown')

        # Draw box
        cv2.rectangle(img_bgr, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, line_width)

        # Draw label
        label = f'{name} {score:.2f}'
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img_bgr, (bbox[0], bbox[1] - th - 5),
                      (bbox[0] + tw, bbox[1]), color, -1)
        cv2.putText(img_bgr, label, (bbox[0], bbox[1] - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return img_bgr


def draw_ground_truth(image: np.ndarray,
                      boxes: np.ndarray,
                      labels: np.ndarray,
                      line_width: int = 2) -> np.ndarray:
    """Draw ground truth boxes on image."""
    img = image.copy()
    if img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    for box, label in zip(boxes, labels):
        bbox = [int(x) for x in box]
        cls_id = int(label)
        color = CLASS_COLORS.get(cls_id, (255, 255, 0))

        cv2.rectangle(img_bgr, (bbox[0], bbox[1]), (bbox[2], bbox[3]),
                      color, line_width)

    return img_bgr


def plot_pr_curve(recalls: List[float],
                  precisions: List[float],
                  ap: float,
                  save_path: str,
                  label: str = 'CSG-MambaDETR'):
    """Plot Precision-Recall curve."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    ax.plot(recalls, precisions, 'b-', linewidth=2, label=f'{label} (AP={ap:.3f})')
    ax.set_xlabel('Recall', fontsize=14)
    ax.set_ylabel('Precision', fontsize=14)
    ax.set_title('Precision-Recall Curve', fontsize=16)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower left', fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_f1_curve(thresholds: List[float],
                  f1_scores: List[float],
                  save_path: str,
                  label: str = 'CSG-MambaDETR'):
    """Plot F1-Score vs Confidence Threshold curve."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    ax.plot(thresholds, f1_scores, 'r-', linewidth=2, label=label)
    best_idx = np.argmax(f1_scores)
    ax.scatter([thresholds[best_idx]], [f1_scores[best_idx]], color='red', s=100, zorder=5)
    ax.annotate(f'Best F1={f1_scores[best_idx]:.3f}\n@ conf={thresholds[best_idx]:.2f}',
                (thresholds[best_idx], f1_scores[best_idx]),
                textcoords='offset points', xytext=(10, -20), fontsize=11)

    ax.set_xlabel('Confidence Threshold', fontsize=14)
    ax.set_ylabel('F1 Score', fontsize=14)
    ax.set_title('F1 Score vs Confidence Threshold', fontsize=16)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower left', fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_calibration_curve(confidences: List[float],
                           accuracies: List[float],
                           ece: float,
                           save_path: str,
                           label: str = 'CSG-MambaDETR'):
    """Plot Confidence Calibration Curve."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    bins = np.linspace(0, 1, 11)
    bin_centers = (bins[:-1] + bins[1:]) / 2

    ax.bar(bin_centers, accuracies, width=0.08, alpha=0.6, label=f'{label} (ECE={ece:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Perfect Calibration')
    ax.set_xlabel('Confidence', fontsize=14)
    ax.set_ylabel('Accuracy', fontsize=14)
    ax.set_title('Confidence Calibration Curve', fontsize=16)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left', fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_training_curves(history: Dict, save_dir: str):
    """Plot training curves: loss, mAP over epochs."""
    epochs = list(range(1, len(history.get('train_loss', [])) + 1))

    # Pad history lists to match epochs length
    n_epochs = len(epochs)
    for key in ['val_loss', 'val_insulator_mAP', 'val_defect_mAP']:
        vals = history.get(key, [])
        if len(vals) < n_epochs:
            vals = vals + [vals[-1]] * (n_epochs - len(vals)) if vals else [0] * n_epochs
            history[key] = vals

    # Loss curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, history.get('train_loss', []), 'b-', label='Train Loss', linewidth=1.5)
    ax1.plot(epochs, history.get('val_loss', []), 'r-', label='Val Loss', linewidth=1.5)
    ax1.set_xlabel('Epoch', fontsize=13)
    ax1.set_ylabel('Loss', fontsize=13)
    ax1.set_title('Training and Validation Loss', fontsize=14)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history.get('val_insulator_mAP', []), 'g-', label='Insulator mAP@0.5', linewidth=1.5)
    ax2.plot(epochs, history.get('val_defect_mAP', []), 'orange', label='Defect mAP@0.5', linewidth=1.5)
    ax2.set_xlabel('Epoch', fontsize=13)
    ax2.set_ylabel('mAP@0.5', fontsize=13)
    ax2.set_title('Validation mAP@0.5', fontsize=14)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()


def plot_comparison_results(image, predictions, ground_truth, save_path):
    """Plot side-by-side comparison: predictions vs ground truth."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))

    # Predictions
    img_pred = image.copy()
    if img_pred.max() <= 1.0:
        img_pred = (img_pred * 255).astype(np.uint8)
    ax1.imshow(img_pred)
    for det in predictions:
        if det['score'] < 0.3:
            continue
        x1, y1, x2, y2 = det['bbox']
        color = 'red' if det['category_id'] == 2 else 'lime'
        rect = Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color=color, linewidth=2)
        ax1.add_patch(rect)
        ax1.text(x1, y1 - 5, f"{CLASS_NAMES.get(det['category_id'], '')} {det['score']:.2f}",
                 color=color, fontsize=8, bbox=dict(facecolor='white', alpha=0.7))
    ax1.set_title('Predictions', fontsize=14)
    ax1.axis('off')

    # Ground truth
    ax2.imshow(img_pred)
    for box, label in zip(ground_truth.get('boxes', []), ground_truth.get('labels', [])):
        x1, y1, x2, y2 = box
        color = 'red' if label == 2 else 'lime'
        rect = Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color=color, linewidth=2)
        ax2.add_patch(rect)
    ax2.set_title('Ground Truth', fontsize=14)
    ax2.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_detection_visualization(image, predictions, save_path, conf_thr=0.3):
    """Save single detection visualization image."""
    result = draw_detections(image, predictions, conf_thr)
    cv2.imwrite(save_path, result)
