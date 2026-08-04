"""
Evaluation Script for CSG-MambaDETR

Usage:
    python eval.py --checkpoint ./outputs/best_model.pth --data_root ../CPLID
"""
import os
import sys
import argparse
import json
import numpy as np
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import config
from data.xml_parser import collect_dataset_info
from data.dataset import (
    CPLIDDataset, Compose, Normalize, Resize, collate_fn, split_dataset
)
from models.csg_mambadetr import build_csg_mambadetr
from utils.metrics import evaluate_model
from utils.visualizer import (
    plot_pr_curve, plot_f1_curve, plot_calibration_curve,
    save_detection_visualization
)


def box_cxcywh_to_xyxy(x):
    """Convert cxcywh to xyxy."""
    if isinstance(x, torch.Tensor):
        x_c, y_c, w, h = x.unbind(-1)
        return torch.stack([x_c - 0.5 * w, y_c - 0.5 * h,
                            x_c + 0.5 * w, y_c + 0.5 * h], dim=-1)
    else:
        x_c, y_c, w, h = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
        x1 = x_c - 0.5 * w
        y1 = y_c - 0.5 * h
        x2 = x_c + 0.5 * w
        y2 = y_c + 0.5 * h
        return np.stack([x1, y1, x2, y2], axis=-1)


def decode_predictions(ins_logits, ins_boxes, def_logits, def_boxes,
                       conf_thr=0.3, input_size=640):
    """Decode model outputs to detection format."""
    predictions = []
    ins_prob = ins_logits.softmax(-1)
    ins_scores, ins_labels = ins_prob[..., :-1].max(-1)

    for i in range(len(ins_scores)):
        score = ins_scores[i].item()
        if score < conf_thr:
            continue
        cx, cy, w, h = ins_boxes[i].cpu().numpy()
        x1 = (cx - w / 2) * input_size
        y1 = (cy - h / 2) * input_size
        x2 = (cx + w / 2) * input_size
        y2 = (cy + h / 2) * input_size
        predictions.append({
            'bbox': [max(0, x1), max(0, y1), min(input_size, x2), min(input_size, y2)],
            'score': score,
            'category_id': ins_labels[i].item() + 1,
        })

    def_prob = def_logits.softmax(-1)
    def_scores, def_labels = def_prob[..., :-1].max(-1)
    for i in range(len(def_scores)):
        score = def_scores[i].item()
        if score < conf_thr:
            continue
        cx, cy, w, h = def_boxes[i].cpu().numpy()
        x1 = (cx - w / 2) * input_size
        y1 = (cy - h / 2) * input_size
        x2 = (cx + w / 2) * input_size
        y2 = (cy + h / 2) * input_size
        predictions.append({
            'bbox': [max(0, x1), max(0, y1), min(input_size, x2), min(input_size, y2)],
            'score': score,
            'category_id': def_labels[i].item() + 1,
        })
    return predictions


@torch.no_grad()
def evaluate(model, dataloader, device, conf_thr=0.5, input_size=640):
    """Run full evaluation."""
    model.eval()
    all_predictions = []
    all_targets = []
    all_confidences = []
    all_correct = []

    for images, targets in tqdm(dataloader, desc='Evaluating'):
        images = images.to(device)
        outputs = model(images)

        for b in range(len(targets)):
            preds = decode_predictions(
                outputs['insulator']['pred_logits'][b],
                outputs['insulator']['pred_boxes'][b],
                outputs['defect']['pred_logits'][b],
                outputs['defect']['pred_boxes'][b],
                conf_thr=0.01,  # Low threshold for PR curve
                input_size=input_size,
            )
            all_predictions.append(preds)

            gt_boxes = box_cxcywh_to_xyxy(targets[b]['boxes'].cpu().numpy()) * input_size
            all_targets.append({
                'boxes': gt_boxes,
                'labels': targets[b]['labels'].cpu().numpy(),
            })

    metrics = evaluate_model(all_predictions, all_targets)
    return metrics, all_predictions, all_targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--data_root', type=str, default='../CPLID')
    parser.add_argument('--output_dir', type=str, default='./outputs/eval')
    parser.add_argument('--conf_thr', type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)

    # Data
    samples = collect_dataset_info(args.data_root,
                                   config['dataset']['normal_dir'],
                                   config['dataset']['defective_dir'])
    _, _, test_samples = split_dataset(samples, config['dataset']['split_ratio'],
                                       config['dataset']['random_seed'])

    transforms = Compose([
        Resize(config['model']['input_size']),
        Normalize(config['augmentation']['normalize_mean'],
                  config['augmentation']['normalize_std']),
    ])

    test_dataset = CPLIDDataset(args.data_root, test_samples,
                                transforms=transforms,
                                use_mosaic=False, use_copypaste=False,
                                input_size=config['model']['input_size'][0])
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False,
                             num_workers=2, collate_fn=collate_fn)

    # Model
    model = build_csg_mambadetr(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Loaded model: {model.get_param_count()['total_M']:.2f}M params")
    print(f"Evaluating on {len(test_dataset)} test images...")

    # Evaluate
    metrics, predictions, targets = evaluate(
        model, test_loader, device, args.conf_thr,
        config['model']['input_size'][0],
    )

    # Print results
    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)
    for k, v in sorted(metrics.items()):
        print(f"  {k}: {v:.4f}")

    # Save metrics
    with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
        json.dump({k: float(v) for k, v in metrics.items()}, f, indent=2)

    print(f"\nResults saved to {args.output_dir}")


if __name__ == '__main__':
    main()
