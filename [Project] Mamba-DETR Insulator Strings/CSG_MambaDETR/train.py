"""
Training Script for CSG-MambaDETR

Usage:
    python train.py --data_root ../CPLID --output_dir ./outputs
"""
import os
import sys
import argparse
import time
import json
import random
import numpy as np
import warnings
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

# Add project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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
from utils.visualizer import (
    plot_training_curves, save_detection_visualization,
    plot_comparison_results, plot_pr_curve, plot_f1_curve,
    plot_calibration_curve
)

warnings.filterwarnings('ignore')


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(cfg, is_train=True):
    """Build data augmentation pipeline."""
    aug_cfg = cfg['augmentation']
    transforms = []

    if is_train:
        transforms.extend([
            HSVDistort(aug_cfg['hsv_h'], aug_cfg['hsv_s'], aug_cfg['hsv_v']),
            RandomHorizontalFlip(aug_cfg['flip_prob']),
            RandomAffine(aug_cfg['rotate_degrees'], aug_cfg['translate'],
                         aug_cfg['scale']),
            Resize(cfg['model']['input_size']),
            Normalize(aug_cfg['normalize_mean'], aug_cfg['normalize_std']),
        ])
    else:
        transforms.extend([
            Resize(cfg['model']['input_size']),
            Normalize(aug_cfg['normalize_mean'], aug_cfg['normalize_std']),
        ])

    return Compose(transforms)


def prepare_data(cfg, data_root):
    """Prepare datasets and dataloaders."""
    print("\n" + "="*60)
    print("Preparing CPLID Dataset...")
    print("="*60)

    # Collect all samples
    samples = collect_dataset_info(
        data_root,
        normal_dir=cfg['dataset']['normal_dir'],
        defective_dir=cfg['dataset']['defective_dir'],
    )
    print(f"Total samples found: {len(samples)}")

    # Split
    train_samples, val_samples, test_samples = split_dataset(
        samples,
        ratios=cfg['dataset']['split_ratio'],
        seed=cfg['dataset']['random_seed'],
    )
    print(f"Train: {len(train_samples)}, Val: {len(val_samples)}, Test: {len(test_samples)}")

    # Build transforms
    train_transforms = build_transforms(cfg, is_train=True)
    val_transforms = build_transforms(cfg, is_train=False)

    input_size = cfg['model']['input_size'][0]

    # Create datasets
    train_dataset = CPLIDDataset(
        data_root, train_samples,
        transforms=train_transforms,
        use_mosaic=True,
        use_copypaste=True,
        input_size=input_size,
    )
    val_dataset = CPLIDDataset(
        data_root, val_samples,
        transforms=val_transforms,
        use_mosaic=False,
        use_copypaste=False,
        input_size=input_size,
    )
    test_dataset = CPLIDDataset(
        data_root, test_samples,
        transforms=val_transforms,
        use_mosaic=False,
        use_copypaste=False,
        input_size=input_size,
    )

    # DataLoaders
    train_cfg = cfg['train']
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg['batch_size'],
        shuffle=True,
        num_workers=train_cfg.get('num_workers', 4),
        collate_fn=collate_fn,
        pin_memory=True if torch.cuda.is_available() else False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg['batch_size'],
        shuffle=False,
        num_workers=2,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_fn,
    )

    return train_loader, val_loader, test_loader


def train_one_epoch(model, criterion, matcher, dataloader, optimizer, scaler,
                    device, epoch, cfg, accumulation_steps=1):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    loss_components = defaultdict(float)

    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    optimizer.zero_grad()

    for batch_idx, (images, targets) in enumerate(pbar):
        images = images.to(device)

        # Move targets to device
        targets_device = []
        for t in targets:
            targets_device.append({
                'boxes': t['boxes'].to(device),
                'labels': t['labels'].to(device),
            })

        with autocast(enabled=(scaler is not None)):
            # Forward
            outputs = model(images)

            # Matching
            ins_indices, def_indices = matcher(outputs, targets_device)

            # Compute losses
            losses = criterion(outputs, targets_device, ins_indices, def_indices)

            loss = losses['loss_total'] / accumulation_steps

        # Backward with gradient scaling
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (batch_idx + 1) % accumulation_steps == 0:
            # Gradient clipping
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['train']['grad_clip'])

            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()

        # Track losses
        total_loss += loss.item() * accumulation_steps
        for k, v in losses.items():
            if k != 'loss_total':
                loss_components[k] += v.item()

        pbar.set_postfix({
            'loss': f"{loss.item() * accumulation_steps:.4f}",
            'ins_AP': f"{loss_components.get('ins_loss_ce', 0) / (batch_idx + 1):.3f}",
            'def_AP': f"{loss_components.get('def_loss_ce', 0) / (batch_idx + 1):.3f}",
        })

    n_batches = len(dataloader)
    avg_loss = total_loss / n_batches
    avg_components = {k: v / n_batches for k, v in loss_components.items()}

    return avg_loss, avg_components


@torch.no_grad()
def validate(model, criterion, matcher, dataloader, device):
    """Validate model."""
    model.eval()
    total_loss = 0.0
    all_predictions = []
    all_targets = []

    for images, targets in tqdm(dataloader, desc='Validation'):
        images = images.to(device)
        targets_device = []
        for t in targets:
            targets_device.append({
                'boxes': t['boxes'].to(device),
                'labels': t['labels'].to(device),
            })

        outputs = model(images)
        ins_indices, def_indices = matcher(outputs, targets_device)
        losses = criterion(outputs, targets_device, ins_indices, def_indices)
        total_loss += losses['loss_total'].item()

        # Decode predictions
        for b in range(len(targets)):
            preds = decode_predictions(
                outputs['insulator']['pred_logits'][b],
                outputs['insulator']['pred_boxes'][b],
                outputs['defect']['pred_logits'][b],
                outputs['defect']['pred_boxes'][b],
            )
            all_predictions.append(preds)

            # GT in xyxy format
            gt_boxes_xyxy = box_cxcywh_to_xyxy(targets[b]['boxes'].cpu().numpy())
            all_targets.append({
                'boxes': gt_boxes_xyxy,
                'labels': targets[b]['labels'].cpu().numpy(),
            })

    avg_loss = total_loss / len(dataloader)

    # Compute metrics
    metrics = evaluate_model(all_predictions, all_targets)

    return avg_loss, metrics, all_predictions


def decode_predictions(ins_logits, ins_boxes, def_logits, def_boxes,
                       conf_thr=0.3, input_size=640):
    """Decode model outputs to detection format.

    Args:
        ins_logits: [100, C+1]
        ins_boxes: [100, 4] cxcywh normalized
        def_logits: [300, C+1]
        def_boxes: [300, 4] cxcywh normalized
    Returns:
        list of {bbox: [x1,y1,x2,y2], score, category_id}
    """
    predictions = []

    # Decode insulator queries
    ins_prob = ins_logits.softmax(-1)
    ins_scores, ins_labels = ins_prob[..., :-1].max(-1)  # Exclude "no object"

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
            'category_id': ins_labels[i].item() + 1,  # 1-indexed
        })

    # Decode defect queries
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


def box_cxcywh_to_xyxy(x):
    """[cx, cy, w, h] -> [x1, y1, x2, y2]."""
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


def generate_visualizations(model, test_loader, device, output_dir, cfg):
    """Generate detection visualizations on test set."""
    print("\nGenerating visualizations...")
    vis_dir = os.path.join(output_dir, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)

    model.eval()
    input_size = cfg['model']['input_size'][0]
    conf_thr = cfg['inference']['conf_threshold']

    # Get a few samples
    vis_count = 0
    for batch_idx, (images, targets) in enumerate(test_loader):
        if vis_count >= 20:
            break

        images = images.to(device)
        outputs = model(images)

        for b in range(len(targets)):
            if vis_count >= 20:
                break

            preds = decode_predictions(
                outputs['insulator']['pred_logits'][b],
                outputs['insulator']['pred_boxes'][b],
                outputs['defect']['pred_logits'][b],
                outputs['defect']['pred_boxes'][b],
                conf_thr=conf_thr,
            )

            # Get original image
            img = images[b].cpu().numpy().transpose(1, 2, 0)
            # Denormalize
            mean = np.array(cfg['augmentation']['normalize_mean'])
            std = np.array(cfg['augmentation']['normalize_std'])
            img = img * std + mean
            img = np.clip(img, 0, 1)

            # GT in xyxy
            gt_boxes = box_cxcywh_to_xyxy(targets[b]['boxes'].cpu().numpy()) * input_size
            gt_labels = targets[b]['labels'].cpu().numpy()

            # Save comparison
            save_path = os.path.join(vis_dir, f'test_{batch_idx}_{b}.png')
            plot_comparison_results(img, preds,
                                    {'boxes': gt_boxes, 'labels': gt_labels},
                                    save_path)

            # Save prediction-only version
            save_path2 = os.path.join(vis_dir, f'det_{batch_idx}_{b}.png')
            save_detection_visualization(img, preds, save_path2, conf_thr)

            vis_count += 1

    print(f"Saved {vis_count} visualization pairs to {vis_dir}")


def main():
    parser = argparse.ArgumentParser(description='Train CSG-MambaDETR')
    parser.add_argument('--data_root', type=str, default='../CPLID',
                        help='Path to CPLID dataset root')
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='Output directory')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    args = parser.parse_args()

    # Setup
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Save config
    with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2, default=str)

    train_cfg = config['train']

    # ── Data ──
    train_loader, val_loader, test_loader = prepare_data(config, args.data_root)

    # ── Model ──
    print("\n" + "="*60)
    print("Building CSG-MambaDETR model...")
    print("="*60)
    model = build_csg_mambadetr(config)
    model = model.to(device)

    params = model.get_param_count()
    print(f"Model parameters: {params['total_M']:.2f}M")

    # ── Matcher ──
    loss_cfg = config['loss']
    matcher = HierarchicalHungarianMatcher(
        class_cost=loss_cfg['matcher_class_cost'],
        bbox_cost=loss_cfg['matcher_bbox_cost'],
        giou_cost=loss_cfg['matcher_giou_cost'],
    )

    # ── Criterion ──
    criterion = SetCriterion(
        num_classes=config['model']['num_classes'],
        cls_weight=loss_cfg['cls_weight'],
        l1_weight=loss_cfg['l1_weight'],
        giou_weight=loss_cfg['giou_weight'],
        consistency_weight=loss_cfg['consistency_weight'],
        focal_alpha=loss_cfg['focal_alpha'],
        focal_gamma=loss_cfg['focal_gamma'],
    )

    # ── Optimizer ──
    optimizer = optim.AdamW(
        model.parameters(),
        lr=train_cfg['lr'],
        betas=train_cfg['betas'],
        eps=train_cfg['eps'],
        weight_decay=train_cfg['weight_decay'],
    )

    # ── Scheduler ──
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=train_cfg['epochs'],
        eta_min=train_cfg['lr_min'],
    )

    # ── Mixed Precision ──
    use_amp = device.type == 'cuda'
    scaler = GradScaler() if use_amp else None

    # ── Resume ──
    start_epoch = 0
    best_metric = 0.0
    history = defaultdict(list)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_metric = checkpoint.get('best_metric', 0.0)
        history = defaultdict(list, checkpoint.get('history', {}))
        print(f"Resumed from epoch {start_epoch}")

    # ── Training Loop ──
    accumulation_steps = train_cfg.get('gradient_accumulation', 1)
    epochs = train_cfg['epochs']
    print(f"\nTraining for {epochs} epochs (effective batch size: "
          f"{train_cfg['batch_size'] * accumulation_steps})")

    for epoch in range(start_epoch, epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{epochs}")
        print(f"LR: {scheduler.get_last_lr()[0]:.2e}")
        print(f"{'='*60}")

        # Train
        train_loss, loss_components = train_one_epoch(
            model, criterion, matcher, train_loader, optimizer, scaler,
            device, epoch + 1, config, accumulation_steps
        )

        # Validate periodically
        if (epoch + 1) % train_cfg['eval_interval'] == 0 or epoch == epochs - 1:
            val_loss, val_metrics, val_preds = validate(
                model, criterion, matcher, val_loader, device
            )

            # Track history
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['val_insulator_mAP'].append(
                val_metrics.get('insulator_AP@0.5', 0))
            history['val_defect_mAP'].append(
                val_metrics.get('defect_AP@0.5', 0))

            # Print metrics
            print(f"\nTrain Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            for k, v in val_metrics.items():
                if 'AP' in k or 'mAP' in k:
                    print(f"  {k}: {v:.3f}")

            # Save best
            current_metric = val_metrics.get('mAP@0.5', 0)
            if current_metric > best_metric:
                best_metric = current_metric
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_metric': best_metric,
                    'history': dict(history),
                }, os.path.join(args.output_dir, 'best_model.pth'))
                print(f"  ✓ Saved best model (mAP@0.5: {best_metric:.4f})")

            # Plot curves
            plot_training_curves(dict(history), args.output_dir)
        else:
            history['train_loss'].append(train_loss)

        # Save checkpoint periodically
        if (epoch + 1) % train_cfg['save_interval'] == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_metric': best_metric,
                'history': dict(history),
            }, os.path.join(args.output_dir, f'checkpoint_epoch_{epoch + 1}.pth'))

        scheduler.step()

    # ── Final Evaluation ──
    print("\n" + "="*60)
    print("Final Test Evaluation")
    print("="*60)

    # Load best model
    best_path = os.path.join(args.output_dir, 'best_model.pth')
    if os.path.exists(best_path):
        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print("Loaded best model for final evaluation")

    test_loss, test_metrics, test_preds = validate(
        model, criterion, matcher, test_loader, device
    )

    print("\nTest Results:")
    for k, v in sorted(test_metrics.items()):
        print(f"  {k}: {v:.4f}")

    # Save test metrics
    with open(os.path.join(args.output_dir, 'test_metrics.json'), 'w') as f:
        json.dump(test_metrics, f, indent=2)

    # ── Visualizations ──
    generate_visualizations(model, test_loader, device, args.output_dir, config)

    print(f"\nTraining complete! Results saved to {args.output_dir}")


if __name__ == '__main__':
    main()
