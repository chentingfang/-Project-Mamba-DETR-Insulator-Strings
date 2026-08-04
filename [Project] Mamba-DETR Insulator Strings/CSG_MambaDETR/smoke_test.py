"""Smoke test: verify model can forward+backward on CPU."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from configs.config import config
from models.csg_mambadetr import build_csg_mambadetr
from models.matcher import HierarchicalHungarianMatcher
from losses.loss import SetCriterion

device = torch.device('cpu')
print('Building model...')
model = build_csg_mambadetr(config).to(device)
params = model.get_param_count()
print(f"Model: {params['total_M']:.2f}M params")

# Mock batch
dummy_img = torch.randn(1, 3, 640, 640)
dummy_targets = [
    {'boxes': torch.tensor([[0.3, 0.3, 0.4, 0.2], [0.6, 0.5, 0.1, 0.08]], dtype=torch.float32),
     'labels': torch.tensor([1, 2], dtype=torch.long)},
]

matcher = HierarchicalHungarianMatcher()
criterion = SetCriterion()

print('Forward pass...')
t0 = time.time()
model.train()
out = model(dummy_img)
t1 = time.time()
print(f"  Forward: {t1-t0:.2f}s")

print('Matching...')
ins_idx, def_idx = matcher(out, dummy_targets)

print('Loss computation...')
losses = criterion(out, dummy_targets, ins_idx, def_idx)
print(f"  Total loss: {losses['loss_total'].item():.4f}")

print('Backward pass...')
t0 = time.time()
losses['loss_total'].backward()
t1 = time.time()
print(f"  Backward: {t1-t0:.2f}s")

print("\n=== Smoke test PASSED ===")
