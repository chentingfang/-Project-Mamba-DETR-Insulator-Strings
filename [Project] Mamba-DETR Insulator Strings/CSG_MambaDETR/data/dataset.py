"""
CPLID Dataset and Data Augmentation Pipeline
"""
import os
import random
import cv2
import numpy as np
from PIL import Image
from typing import Dict, List, Tuple, Optional

import torch
from torch.utils.data import Dataset

from .xml_parser import parse_voc_xml, get_category_mapping


# ═══════════════════════════════════════════════════
# Data Augmentation
# ═══════════════════════════════════════════════════

class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, targets):
        for t in self.transforms:
            image, targets = t(image, targets)
        return image, targets


class Normalize:
    def __init__(self, mean, std):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)

    def __call__(self, image, targets):
        image = image.astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        return image, targets


class Resize:
    def __init__(self, size):
        self.size = (size[1], size[0]) if isinstance(size, (list, tuple)) else (size, size)

    def __call__(self, image, targets):
        h, w = image.shape[:2]
        new_w, new_h = self.size
        scale_x = new_w / w
        scale_y = new_h / h
        image = cv2.resize(image, self.size, interpolation=cv2.INTER_LINEAR)
        if 'boxes' in targets and len(targets['boxes']) > 0:
            boxes = targets['boxes']
            boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale_x
            boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale_y
            targets['boxes'] = boxes
        return image, targets


class RandomHorizontalFlip:
    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, image, targets):
        if random.random() < self.prob:
            image = np.ascontiguousarray(image[:, ::-1, :])
            if 'boxes' in targets and len(targets['boxes']) > 0:
                w = image.shape[1]
                boxes = targets['boxes']
                x1, x2 = boxes[:, 0].copy(), boxes[:, 2].copy()
                boxes[:, 0] = w - x2
                boxes[:, 2] = w - x1
                targets['boxes'] = boxes
        return image, targets


class RandomAffine:
    def __init__(self, degrees=10, translate=0.1, scale=(0.5, 1.5)):
        self.degrees = degrees
        self.translate = translate
        self.scale = scale

    def __call__(self, image, targets):
        h, w = image.shape[:2]
        # Rotation
        angle = random.uniform(-self.degrees, self.degrees)
        # Scale
        scale = random.uniform(*self.scale)
        # Translation
        dx = random.uniform(-self.translate, self.translate) * w
        dy = random.uniform(-self.translate, self.translate) * h

        center = (w / 2, h / 2)
        M = cv2.getRotationMatrix2D(center, angle, scale)
        M[0, 2] += dx
        M[1, 2] += dy

        image = cv2.warpAffine(image, M, (w, h), borderValue=(114, 114, 114))

        if 'boxes' in targets and len(targets['boxes']) > 0:
            boxes = targets['boxes']
            # Transform each corner
            new_boxes = []
            for box in boxes:
                x1, y1, x2, y2 = box
                corners = np.array([
                    [x1, y1], [x2, y1], [x2, y2], [x1, y2]
                ], dtype=np.float32)
                corners = cv2.transform(corners.reshape(1, -1, 2), M).reshape(-1, 2)
                nx1 = corners[:, 0].min()
                ny1 = corners[:, 1].min()
                nx2 = corners[:, 0].max()
                ny2 = corners[:, 1].max()
                # Clip to image bounds
                nx1 = max(0, min(nx1, w))
                ny1 = max(0, min(ny1, h))
                nx2 = max(0, min(nx2, w))
                ny2 = max(0, min(ny2, h))
                if nx2 - nx1 > 1 and ny2 - ny1 > 1:
                    new_boxes.append([nx1, ny1, nx2, ny2])
            if new_boxes:
                targets['boxes'] = np.array(new_boxes, dtype=np.float32)
            else:
                targets['boxes'] = np.zeros((0, 4), dtype=np.float32)
        return image, targets


class HSVDistort:
    """HSV color jittering to simulate lighting/weather conditions."""
    def __init__(self, hgain=0.015, sgain=0.7, vgain=0.4):
        self.hgain = hgain
        self.sgain = sgain
        self.vgain = vgain

    def __call__(self, image, targets):
        if random.random() < 0.5:
            r = np.random.uniform(-1, 1, 3) * [self.hgain, self.sgain, self.vgain] + 1
            hue, sat, val = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
            dtype = image.dtype
            x = np.arange(0, 256, dtype=r.dtype)
            lut_hue = ((x * r[0]) % 180).astype(dtype)
            lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
            lut_val = np.clip(x * r[2], 0, 255).astype(dtype)
            hue = cv2.LUT(hue, lut_hue)
            sat = cv2.LUT(sat, lut_sat)
            val = cv2.LUT(val, lut_val)
            image = cv2.cvtColor(cv2.merge([hue, sat, val]), cv2.COLOR_HSV2BGR)
        return image, targets


class Mosaic4:
    """Mosaic-4 augmentation: stitch 4 images into one."""
    def __init__(self, prob=0.5, size=640):
        self.prob = prob
        self.size = size

    def __call__(self, image, targets, dataset=None, index=0):
        if random.random() > self.prob:
            return image, targets

        if dataset is None:
            return image, targets

        s = self.size
        mosaic_border = [-s // 2, -s // 2]
        yc, xc = (int(random.uniform(-x, 2 * s + x)) for x in mosaic_border)

        # Pick 3 other random indices
        indices = [index] + random.choices(range(len(dataset)), k=3)
        random.shuffle(indices)

        result_image = np.full((s * 2, s * 2, 3), 114, dtype=np.uint8)
        result_boxes = []
        result_labels = []

        for i, idx in enumerate(indices):
            img, ann = dataset.load_image_and_annotations(idx)
            h, w = img.shape[:2]

            if i == 0:  # Top-left
                x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
                x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
            elif i == 1:  # Top-right
                x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, s * 2), yc
                x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
            elif i == 2:  # Bottom-left
                x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(s * 2, yc + h)
                x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
            else:  # Bottom-right
                x1a, y1a, x2a, y2a = xc, yc, min(xc + w, s * 2), min(s * 2, yc + h)
                x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)

            x1a, y1a, x2a, y2a = int(x1a), int(y1a), int(x2a), int(y2a)
            x1b, y1b, x2b, y2b = int(x1b), int(y1b), int(x2b), int(y2b)

            if x2a > x1a and y2a > y1a:
                result_image[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
                pad_w = x1a - x1b
                pad_h = y1a - y1b
                if 'boxes' in ann and len(ann['boxes']) > 0:
                    boxes = ann['boxes'].copy()
                    boxes[:, [0, 2]] += pad_w
                    boxes[:, [1, 3]] += pad_h
                    # Clip
                    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(x1a, x2a)
                    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(y1a, y2a)
                    # Filter valid boxes
                    w_box = boxes[:, 2] - boxes[:, 0]
                    h_box = boxes[:, 3] - boxes[:, 1]
                    valid = (w_box > 4) & (h_box > 4)
                    if valid.any():
                        result_boxes.append(boxes[valid])
                        if 'labels' in ann:
                            result_labels.append(np.array(ann['labels'])[valid])

        # Crop to center
        result_image = result_image[s // 2: s // 2 + s, s // 2: s // 2 + s]
        if result_boxes:
            boxes = np.concatenate(result_boxes, axis=0)
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] - s // 2, 0, s)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] - s // 2, 0, s)
            valid = (boxes[:, 2] - boxes[:, 0] > 4) & (boxes[:, 3] - boxes[:, 1] > 4)
            targets['boxes'] = boxes[valid]
            if result_labels:
                targets['labels'] = np.concatenate(result_labels)[valid]
        else:
            targets['boxes'] = np.zeros((0, 4), dtype=np.float32)
            targets['labels'] = np.zeros((0,), dtype=np.int64)

        return result_image, targets


class CopyPaste:
    """CopyPaste augmentation for defect samples."""
    def __init__(self, prob=0.3):
        self.prob = prob

    def __call__(self, image, targets, dataset=None, index=0):
        if random.random() > self.prob:
            return image, targets
        if dataset is None:
            return image, targets

        # Find a defect sample to copy from
        defect_indices = dataset.defect_indices
        if not defect_indices:
            return image, targets

        src_idx = random.choice(defect_indices)
        src_img, src_ann = dataset.load_image_and_annotations(src_idx)

        if 'boxes' not in src_ann or len(src_ann['boxes']) == 0:
            return image, targets

        # Only copy defect boxes from source
        src_labels = src_ann.get('labels', [])
        defect_mask = np.array(src_labels) == 2  # defect category
        if not defect_mask.any():
            return image, targets

        defect_boxes = src_ann['boxes'][defect_mask]
        h, w = image.shape[:2]
        src_h, src_w = src_img.shape[:2]

        # Paste onto insulator region if available, else random position
        if 'boxes' in targets and len(targets['boxes']) > 0:
            insulator_boxes = targets['boxes'][np.array(targets.get('labels', [])) == 1]
            if len(insulator_boxes) > 0:
                target_box = insulator_boxes[random.randint(0, len(insulator_boxes) - 1)]
                x1_t, y1_t, x2_t, y2_t = target_box.astype(int)
            else:
                x1_t, y1_t, x2_t, y2_t = 10, 10, w - 10, h - 10
        else:
            x1_t, y1_t, x2_t, y2_t = 10, 10, w - 10, h - 10

        for box in defect_boxes:
            bx1, by1, bx2, by2 = box.astype(int)
            bw = bx2 - bx1
            bh = by2 - by1
            if bw <= 0 or bh <= 0:
                continue

            # Random position within target region
            if x2_t - x1_t > bw and y2_t - y1_t > bh:
                nx = random.randint(x1_t, max(x1_t + 1, x2_t - bw))
                ny = random.randint(y1_t, max(y1_t + 1, y2_t - bh))

                # Copy patch
                patch = src_img[by1:by2, bx1:bx2].copy()
                ph, pw = patch.shape[:2]
                if ny + ph > h or nx + pw > w:
                    continue

                # Blend
                mask_bg = (image[ny:ny + ph, nx:nx + pw] * 0.5).astype(np.uint8)
                mask_fg = (patch * 0.5).astype(np.uint8)
                image[ny:ny + ph, nx:nx + pw] = mask_bg + mask_fg

                # Add box
                new_box = np.array([[nx, ny, nx + pw, ny + ph]], dtype=np.float32)
                if len(targets.get('boxes', [])) > 0:
                    targets['boxes'] = np.concatenate([targets['boxes'], new_box])
                    targets['labels'] = np.concatenate([targets['labels'], [2]])
                else:
                    targets['boxes'] = new_box
                    targets['labels'] = np.array([2])

        return image, targets


# ═══════════════════════════════════════════════════
# CPLID Dataset
# ═══════════════════════════════════════════════════

class CPLIDDataset(Dataset):
    """CPLID Dataset for insulator string and defect detection."""

    def __init__(self,
                 data_root: str,
                 samples: List[Dict],
                 transforms=None,
                 use_mosaic: bool = True,
                 use_copypaste: bool = True,
                 input_size: int = 640):
        self.data_root = data_root
        self.samples = samples
        self.transforms = transforms
        self.input_size = input_size
        self.cat_map = get_category_mapping()
        self.mosaic = Mosaic4(prob=0.5, size=input_size) if use_mosaic else None
        self.copypaste = CopyPaste(prob=0.3) if use_copypaste else None

        # Cache defect sample indices for CopyPaste
        self.defect_indices = [i for i, s in enumerate(samples) if s['subset'] == 'defective']
        self._cache = {}

    def __len__(self) -> int:
        return len(self.samples)

    def load_image_and_annotations(self, idx: int) -> Tuple[np.ndarray, Dict]:
        """Load image and annotations, return raw format."""
        if idx in self._cache:
            return self._cache[idx]

        sample = self.samples[idx]
        # Read image (workaround for cv2.imread Chinese path issue on Windows)
        img = cv2.imdecode(np.fromfile(sample['image_path'], dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {sample['image_path']}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Parse XML
        ann = parse_voc_xml(sample['xml_path'])
        boxes = []
        labels = []
        for obj in ann['objects']:
            if obj['name'] in self.cat_map:
                boxes.append(obj['bbox'])
                labels.append(self.cat_map[obj['name']])

        targets = {
            'boxes': np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32),
            'labels': np.array(labels, dtype=np.int64) if labels else np.zeros((0,), dtype=np.int64),
        }

        self._cache[idx] = (img, targets)
        return img, targets

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict]:
        img, targets = self.load_image_and_annotations(idx)

        # Mosaic augmentation (training only, applied before other transforms)
        if self.mosaic is not None:
            img, targets = self.mosaic(img, targets, dataset=self, index=idx)

        # CopyPaste augmentation
        if self.copypaste is not None:
            img, targets = self.copypaste(img, targets, dataset=self, index=idx)

        # Apply transform pipeline
        if self.transforms is not None:
            img, targets = self.transforms(img, targets)

        # Convert to tensor format
        img = torch.from_numpy(img).permute(2, 0, 1).float()

        boxes = targets['boxes']
        labels = targets['labels']

        # Ensure boxes and labels are consistent (defensive)
        if len(boxes) != len(labels):
            min_len = min(len(boxes), len(labels))
            boxes = boxes[:min_len] if isinstance(boxes, np.ndarray) else boxes
            labels = labels[:min_len] if isinstance(labels, np.ndarray) else labels

        # Convert boxes to [cx, cy, w, h] normalized format
        h, w = self.input_size, self.input_size
        if len(boxes) > 0:
            boxes_xyxy = boxes.copy()
            cx = (boxes_xyxy[:, 0] + boxes_xyxy[:, 2]) / 2.0 / w
            cy = (boxes_xyxy[:, 1] + boxes_xyxy[:, 3]) / 2.0 / h
            bw = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) / w
            bh = (boxes_xyxy[:, 3] - boxes_xyxy[:, 1]) / h
            boxes_cxcywh = np.stack([cx, cy, bw, bh], axis=1)
        else:
            boxes_cxcywh = np.zeros((0, 4), dtype=np.float32)

        target = {
            'boxes': torch.from_numpy(boxes_cxcywh).float(),
            'labels': torch.from_numpy(labels).long(),
            'image_id': torch.tensor([idx]),
            'orig_size': torch.tensor([h, w]),
            'size': torch.tensor([h, w]),
        }

        return img, target


def collate_fn(batch):
    """Custom collate function for variable number of targets."""
    images = []
    targets = []
    for img, tgt in batch:
        images.append(img)
        targets.append(tgt)
    return torch.stack(images, 0), targets


def split_dataset(samples: List[Dict],
                  ratios: List[float] = [0.7, 0.2, 0.1],
                  seed: int = 42) -> Tuple[List, List, List]:
    """Split samples into train/val/test sets with stratified sampling.

    Splits are performed independently within normal/defective subsets to maintain
    the normal-to-defective ratio across all splits.
    """
    random.seed(seed)
    np.random.seed(seed)

    normal_samples = [s for s in samples if s['subset'] == 'normal']
    defective_samples = [s for s in samples if s['subset'] == 'defective']

    train, val, test = [], [], []

    for subset_samples in [normal_samples, defective_samples]:
        n = len(subset_samples)
        indices = list(range(n))
        random.shuffle(indices)

        n_train = int(n * ratios[0])
        n_val = int(n * ratios[1])

        train.extend([subset_samples[i] for i in indices[:n_train]])
        val.extend([subset_samples[i] for i in indices[n_train:n_train + n_val]])
        test.extend([subset_samples[i] for i in indices[n_train + n_val:]])

    return train, val, test
