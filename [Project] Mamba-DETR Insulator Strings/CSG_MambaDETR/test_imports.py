"""Quick test to verify all imports and model forward pass work."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np

# Test config
from configs.config import config
print("Config loaded OK")

# Test data
from data.xml_parser import collect_dataset_info, parse_voc_xml
print("XML parser loaded OK")

from data.dataset import CPLIDDataset, Compose, Normalize, Resize, split_dataset
print("Dataset module loaded OK")

# Test models
from models.backbone.da_ss2d import DA_SS2D
print("DA_SS2D loaded OK")

from models.backbone.vmamba import VMambaBackbone
print("VMamba backbone loaded OK")

from models.csgm import CSGM
print("CSGM loaded OK")

from models.detection_head import DualQueryDetectionHead
print("Detection head loaded OK")

from models.matcher import HungarianMatcher, HierarchicalHungarianMatcher
print("Matcher loaded OK")

from models.csg_mambadetr import CSGMambaDETR, build_csg_mambadetr
print("Full model loaded OK")

from losses.loss import SetCriterion
print("Losses loaded OK")

from utils.metrics import evaluate_model
print("Metrics loaded OK")

from utils.visualizer import draw_detections
print("Visualizer loaded OK")

# Test model instantiation and forward pass
model = build_csg_mambadetr(config)
params = model.get_param_count()
print(f"Model built: {params['total_M']:.2f}M parameters")

dummy = torch.randn(2, 3, 640, 640)
model.eval()
with torch.no_grad():
    out = model(dummy)

print("Forward pass OK")
print(f"  Insulator logits shape: {out['insulator']['pred_logits'].shape}")
print(f"  Defect logits shape:    {out['defect']['pred_logits'].shape}")
print(f"  Insulator boxes shape:  {out['insulator']['pred_boxes'].shape}")
print(f"  Defect boxes shape:     {out['defect']['pred_boxes'].shape}")

# Test data loading
data_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'CPLID')
if os.path.exists(data_root):
    samples = collect_dataset_info(data_root)
    print(f"\nCPLID samples found: {len(samples)}")

    train_s, val_s, test_s = split_dataset(samples, [0.7, 0.2, 0.1], 42)
    print(f"Split: train={len(train_s)}, val={len(val_s)}, test={len(test_s)}")

    from data.dataset import RandomHorizontalFlip, RandomAffine, HSVDistort
    transforms = Compose([
        HSVDistort(0.015, 0.7, 0.4),
        RandomHorizontalFlip(0.5),
        RandomAffine(10, 0.1, (0.5, 1.5)),
        Resize([640, 640]),
        Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_dataset = CPLIDDataset(data_root, train_s, transforms=transforms,
                                 use_mosaic=False, use_copypaste=False, input_size=640)
    img, target = train_dataset[0]
    print(f"Sample image shape: {img.shape}")
    print(f"Sample target boxes: {target['boxes'].shape}")
    print(f"Sample target labels: {target['labels']}")
else:
    print(f"\nCPLID data root not found at: {data_root}")
    print("Data loading test skipped")

print("\n=== All tests passed! ===")
