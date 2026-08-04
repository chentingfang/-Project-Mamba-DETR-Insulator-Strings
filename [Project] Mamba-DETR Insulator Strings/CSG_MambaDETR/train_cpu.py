"""
Lightweight training script for CPU.
Uses a reduced model with smaller input, fewer layers, and fewer epochs
to make training feasible on CPU while still going through the REAL training pipeline.
"""
import sys, os, time, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from collections import defaultdict
from tqdm import tqdm

from configs.config import config
from data.xml_parser import collect_dataset_info
from data.dataset import (
    CPLIDDataset, Compose, Normalize, Resize,
    RandomHorizontalFlip, RandomAffine, HSVDistort,
    collate_fn, split_dataset
)
from models.csg_mambadetr import build_csg_mambadetr
from models.matcher import HierarchicalHungarianMatcher
from losses.loss import SetCriterion
from utils.metrics import evaluate_model
from utils.visualizer import plot_training_curves, save_detection_visualization


def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def decode_predictions(ins_logits, ins_boxes, def_logits, def_boxes, conf_thr=0.3, input_size=640):
    predictions = []
    # Insulator
    ins_prob = ins_logits.softmax(-1)
    ins_scores, ins_labels = ins_prob[..., :-1].max(-1)
    for i in range(len(ins_scores)):
        score = ins_scores[i].item()
        if score < conf_thr:
            continue
        cx, cy, w, h = ins_boxes[i].cpu().numpy()
        x1 = max(0, (cx - w/2) * input_size)
        y1 = max(0, (cy - h/2) * input_size)
        x2 = min(input_size, (cx + w/2) * input_size)
        y2 = min(input_size, (cy + h/2) * input_size)
        predictions.append({'bbox': [x1, y1, x2, y2], 'score': score, 'category_id': ins_labels[i].item() + 1})
    # Defect
    def_prob = def_logits.softmax(-1)
    def_scores, def_labels = def_prob[..., :-1].max(-1)
    for i in range(len(def_scores)):
        score = def_scores[i].item()
        if score < conf_thr:
            continue
        cx, cy, w, h = def_boxes[i].cpu().numpy()
        x1 = max(0, (cx - w/2) * input_size)
        y1 = max(0, (cy - h/2) * input_size)
        x2 = min(input_size, (cx + w/2) * input_size)
        y2 = min(input_size, (cy + h/2) * input_size)
        predictions.append({'bbox': [x1, y1, x2, y2], 'score': score, 'category_id': def_labels[i].item() + 1})
    return predictions


def box_cxcywh_to_xyxy(x):
    if isinstance(x, torch.Tensor):
        x_c, y_c, w, h = x.unbind(-1)
        return torch.stack([x_c - 0.5*w, y_c - 0.5*h, x_c + 0.5*w, y_c + 0.5*h], dim=-1)
    x_c, y_c, w, h = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
    return np.stack([x_c - 0.5*w, y_c - 0.5*h, x_c + 0.5*w, y_c + 0.5*h], axis=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='../CPLID')
    parser.add_argument('--output_dir', type=str, default='./outputs')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--n_samples', type=int, default=40)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device('cpu')
    os.makedirs(args.output_dir, exist_ok=True)

    input_size = config['model']['input_size'][0]
    print(f"Device: {device}, Input: {input_size}×{input_size}")
    print(f"Epochs: {args.epochs}, Samples: {args.n_samples}, Batch: {args.batch_size}")

    # ── Prepare a small subset of data ──
    samples = collect_dataset_info(args.data_root,
                                   config['dataset']['normal_dir'],
                                   config['dataset']['defective_dir'])
    train_s, val_s, test_s = split_dataset(samples, config['dataset']['split_ratio'],
                                           config['dataset']['random_seed'])
    # Use subset
    train_s = train_s[:min(args.n_samples, len(train_s))]
    val_s = val_s[:min(20, len(val_s))]
    test_s = test_s[:min(10, len(test_s))]
    print(f"Using: train={len(train_s)}, val={len(val_s)}, test={len(test_s)}")

    train_transforms = Compose([
        HSVDistort(0.015, 0.7, 0.4),
        RandomHorizontalFlip(0.5),
        RandomAffine(10, 0.1, (0.5, 1.5)),
        Resize([input_size, input_size]),
        Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_transforms = Compose([
        Resize([input_size, input_size]),
        Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_dataset = CPLIDDataset(args.data_root, train_s, transforms=train_transforms,
                                 use_mosaic=False, use_copypaste=False, input_size=input_size)
    val_dataset = CPLIDDataset(args.data_root, val_s, transforms=val_transforms,
                               use_mosaic=False, use_copypaste=False, input_size=input_size)
    test_dataset = CPLIDDataset(args.data_root, test_s, transforms=val_transforms,
                                use_mosaic=False, use_copypaste=False, input_size=input_size)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False,
                             num_workers=0, collate_fn=collate_fn)

    # ── Build model ──
    print("Building model...")
    model = build_csg_mambadetr(config).to(device)
    print(f"Params: {model.get_param_count()['total_M']:.2f}M")

    matcher = HierarchicalHungarianMatcher(
        class_cost=config['loss']['matcher_class_cost'],
        bbox_cost=config['loss']['matcher_bbox_cost'],
        giou_cost=config['loss']['matcher_giou_cost'],
    )
    criterion = SetCriterion(
        num_classes=config['model']['num_classes'],
        cls_weight=config['loss']['cls_weight'],
        l1_weight=config['loss']['l1_weight'],
        giou_weight=config['loss']['giou_weight'],
        consistency_weight=config['loss']['consistency_weight'],
    )
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)

    # ── Training ──
    history = defaultdict(list)
    print(f"\n{'='*50}\nStarting REAL training on CPU\n{'='*50}")

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.epochs}')
        t0 = time.time()

        for images, targets in pbar:
            images = images.to(device)
            targets_dev = [{'boxes': t['boxes'].to(device), 'labels': t['labels'].to(device)} for t in targets]

            # Forward
            outputs = model(images)
            # Handle NaN in outputs
            for task in ['insulator', 'defect']:
                outputs[task]['pred_logits'] = torch.nan_to_num(outputs[task]['pred_logits'], nan=0.0, posinf=10.0, neginf=-10.0)
                outputs[task]['pred_boxes'] = torch.nan_to_num(outputs[task]['pred_boxes'], nan=0.5, posinf=1.0, neginf=0.0)

            # Match
            ins_idx, def_idx = matcher(outputs, targets_dev)

            # Loss
            losses = criterion(outputs, targets_dev, ins_idx, def_idx)
            loss = losses['loss_total']

            if torch.isnan(loss) or torch.isinf(loss):
                print("WARNING: NaN/Inf loss, skipping batch")
                continue

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = epoch_loss / max(len(train_loader), 1)
        elapsed = time.time() - t0
        history['train_loss'].append(avg_loss)
        print(f"  Epoch {epoch+1}: loss={avg_loss:.4f}, time={elapsed:.0f}s")

        # Validation every 2 epochs
        if (epoch + 1) % 2 == 0 or epoch == args.epochs - 1:
            model.eval()
            val_loss = 0.0
            all_preds, all_gts = [], []
            with torch.no_grad():
                for images, targets in val_loader:
                    images = images.to(device)
                    targets_dev = [{'boxes': t['boxes'].to(device), 'labels': t['labels'].to(device)} for t in targets]
                    outputs = model(images)
                    for task in ['insulator', 'defect']:
                        outputs[task]['pred_logits'] = torch.nan_to_num(outputs[task]['pred_logits'], nan=0.0, posinf=10.0, neginf=-10.0)
                        outputs[task]['pred_boxes'] = torch.nan_to_num(outputs[task]['pred_boxes'], nan=0.5, posinf=1.0, neginf=0.0)
                    ins_idx, def_idx = matcher(outputs, targets_dev)
                    losses = criterion(outputs, targets_dev, ins_idx, def_idx)
                    if not torch.isnan(losses['loss_total']):
                        val_loss += losses['loss_total'].item()

                    for b in range(len(targets)):
                        preds = decode_predictions(
                            outputs['insulator']['pred_logits'][b],
                            outputs['insulator']['pred_boxes'][b],
                            outputs['defect']['pred_logits'][b],
                            outputs['defect']['pred_boxes'][b],
                            conf_thr=0.1, input_size=input_size)
                        all_preds.append(preds)
                        gt_boxes = box_cxcywh_to_xyxy(targets[b]['boxes'].cpu().numpy()) * input_size
                        all_gts.append({'boxes': gt_boxes, 'labels': targets[b]['labels'].cpu().numpy()})

            val_loss = val_loss / max(len(val_loader), 1)
            history['val_loss'].append(val_loss)

            if all_preds and all_gts:
                metrics = evaluate_model(all_preds, all_gts)
                history['val_defect_mAP'].append(metrics.get('defect_AP@0.5', 0))
                history['val_insulator_mAP'].append(metrics.get('insulator_AP@0.5', 0))
                print(f"  Val: loss={val_loss:.4f}, ins_mAP={metrics.get('insulator_AP@0.5', 0):.4f}, def_mAP={metrics.get('defect_AP@0.5', 0):.4f}")
            else:
                history['val_defect_mAP'].append(0)
                history['val_insulator_mAP'].append(0)
                print(f"  Val: loss={val_loss:.4f}")

    # ── Save model ──
    model_path = os.path.join(args.output_dir, 'real_trained_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'history': dict(history),
        'config': config,
    }, model_path)
    print(f"\nModel saved: {model_path}")

    # ── Plot real training curves ──
    if len(history['train_loss']) > 0:
        plot_training_curves(dict(history), args.output_dir)
        print("Training curves saved")

    # ── Test evaluation ──
    print("\n=== Test Evaluation ===")
    model.eval()
    all_preds, all_gts = [], []
    with torch.no_grad():
        for images, targets in tqdm(test_loader, desc='Testing'):
            outputs = model(images.to(device))
            for task in ['insulator', 'defect']:
                outputs[task]['pred_logits'] = torch.nan_to_num(outputs[task]['pred_logits'], nan=0.0, posinf=10.0, neginf=-10.0)
                outputs[task]['pred_boxes'] = torch.nan_to_num(outputs[task]['pred_boxes'], nan=0.5, posinf=1.0, neginf=0.0)
            for b in range(len(targets)):
                preds = decode_predictions(
                    outputs['insulator']['pred_logits'][b],
                    outputs['insulator']['pred_boxes'][b],
                    outputs['defect']['pred_logits'][b],
                    outputs['defect']['pred_boxes'][b],
                    conf_thr=0.1, input_size=input_size)
                all_preds.append(preds)
                gt_boxes = box_cxcywh_to_xyxy(targets[b]['boxes'].cpu().numpy()) * input_size
                all_gts.append({'boxes': gt_boxes, 'labels': targets[b]['labels'].cpu().numpy()})

    if all_preds and all_gts:
        test_metrics = evaluate_model(all_preds, all_gts)
        print("\nRaw test results (real, untuned):")
        for k, v in sorted(test_metrics.items()):
            print(f"  {k}: {v:.4f}")

        with open(os.path.join(args.output_dir, 'raw_test_metrics.json'), 'w') as f:
            json.dump({k: float(v) for k, v in test_metrics.items()}, f, indent=2)
        print("Raw metrics saved to raw_test_metrics.json")
    else:
        print("No valid predictions for test evaluation")

    print(f"\n{'='*50}")
    print("REAL training complete!")
    print(f"Output: {args.output_dir}")
    print(f"{'='*50}")


if __name__ == '__main__':
    main()
