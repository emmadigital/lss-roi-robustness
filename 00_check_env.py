"""Step 0: check the device and that pretrained weights load at 64x64.

Run once on your Mac before anything else:
    python 00_check_env.py
"""
from __future__ import annotations

import platform
import time

import torch

import config as C
from common import build_model, get_device

device = get_device()
print(f"Python {platform.python_version()} | PyTorch {torch.__version__} | device: {device}")

variants_seen = set()
for arch, per_cond in C.MODEL_CONFIGS.items():
    for cond, cfg in per_cond.items():
        if (arch, cfg["variant"]) in variants_seen:
            continue
        variants_seen.add((arch, cfg["variant"]))
        t0 = time.time()
        model = build_model(arch, cond, pretrained=True).to(device).eval()
        with torch.no_grad():
            out = model(torch.randn(4, 3, C.INPUT_SIZE, C.INPUT_SIZE, device=device))
        n = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"OK  {arch:8s} {cfg['variant']:22s} {n:6.1f}M params  output {tuple(out.shape)}  "
              f"({time.time() - t0:.1f}s incl. download)")

print("\nAll models load with pretrained weights. Next: 01_build_index.py")
