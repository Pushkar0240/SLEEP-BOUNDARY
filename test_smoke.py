"""Quick smoke test for model.py and boundary_detection.py"""
import sys
sys.path.insert(0, ".")

# --- Test model.py ---
from src.model import SleepBoundaryDetector, FocalLoss, CNNBlock, BiLSTMBlock, CRFLayer
print("model.py OK - all classes importable")

cfg = {'cnn_filters': [64, 128], 'hidden_size': 128, 'num_layers': 2, 'num_tags': 5}
m = SleepBoundaryDetector(input_dim=128, config=cfg)
n_params = sum(p.numel() for p in m.parameters())
print(f"  Model params: {n_params:,}")

import torch
x = torch.randn(2, 20, 128)
# forward with tags=None returns list of lists of decoded sequences
out = m(x)
print(f"  Inference predictions len: {len(out)}")

# Test with tags (training mode)
tags = torch.zeros(2, 20, dtype=torch.long)
out_train = m(x, tags=tags)
print(f"  Training loss: {out_train.item():.4f}")

# Test boundary prediction
# predict_boundary returns a list of boundary indices
boundary = m.predict_boundary(x[0].unsqueeze(0))
print(f"  Detected boundary index: {boundary[0]}")

# Test focal loss
fl = FocalLoss(gamma=2.0)
logits = torch.randn(8, 5)
targets = torch.randint(0, 5, (8,))
loss = fl(logits, targets)
print(f"  Focal loss: {loss.item():.4f}")

# --- Test boundary_detection.py ---
from src.boundary_detection import BayesianChangePointDetector, BoundaryRefiner, BOCPDConfig
import numpy as np
print("\nboundary_detection.py OK")

det = BayesianChangePointDetector(hazard_rate=100)
sig = np.concatenate([np.random.randn(50), np.random.randn(50) + 3])
r = det.detect(sig)
print(f"  Run-length posterior shape: {r['run_length_posterior'].shape}")

b = det.find_boundary(r["change_point_probs"], threshold=0.3)
print(f"  Detected boundary at index: {b}")

# Test BoundaryRefiner
features = np.column_stack([
    np.concatenate([np.random.randn(50), np.random.randn(50) + 2]),
    np.concatenate([np.random.randn(50) * 0.5, np.random.randn(50) * 0.5 + 1.5]),
])
refiner = BoundaryRefiner(config=BOCPDConfig(hazard_rate=50, threshold=0.2, window_epochs=10))
result = refiner.refine_boundary(features, coarse_boundary_epoch=50)
print(f"  Refined boundary: {result['refined_boundary']}")
print(f"  Window: [{result['window_start']}, {result['window_end']})")

print("\nAll smoke tests passed!")
