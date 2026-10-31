"""Step 4: apply every ROI perturbation to the test set and predict with every trained model.

Freeze config.py (commit + tag, and date your analysis plan) BEFORE running this step.

Usage:
    python 04_perturb_predict.py --data-root ~/data/rsna2024 --work ~/lss-work

Writes:
  <work>/results/predictions.csv.gz   one row per ROI x perturbation x model
  <work>/results/test_crops_<condition>.npz   the perturbed crops (for Figure 3)
  <work>/results/frozen_config.json   the grid and a hash of config.py used for this run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config as C
from common import build_model, get_device, perturbed_crop, run_name, to_tensor_batch

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", required=True)
ap.add_argument("--work", required=True)
args = ap.parse_args()
work = Path(args.work)
res = work / "results"
res.mkdir(parents=True, exist_ok=True)
device = get_device()
grid = C.perturbation_grid()

def valid_seeds(arch: str, cond: str) -> list[int]:
    """Seeds of the valid (non-collapsed) models on disk; collapsed runs live in models/collapsed/."""
    return sorted(int(p.stem.split("seed")[-1]) for p in (work / "models").glob(f"{arch}__{cond}__seed*.pt"))


seeds_used = {f"{a}/{c}": valid_seeds(a, c) for a in C.MODEL_CONFIGS for c in C.CONDITIONS}
cfg_hash = hashlib.sha256(Path(C.__file__).read_bytes()).hexdigest()[:16]
(res / "frozen_config.json").write_text(json.dumps(dict(
    config_sha256_16=cfg_hash, grid=grid, seeds_used=seeds_used,
    run_at=time.strftime("%Y-%m-%d %H:%M:%S")), indent=2))
for k, v in seeds_used.items():
    if len(v) != len(C.TRAIN_SEEDS):
        print(f"WARNING: {k} has {len(v)} valid models, expected {len(C.TRAIN_SEEDS)}")
print(f"config.py hash {cfg_hash}; {len(grid)} perturbation conditions incl. unperturbed")

idx = pd.read_csv(work / "index.csv")
frames = []
for cond in C.CONDITIONS:
    have = set(np.load(work / "crops" / f"{cond}.npz")["roi_id"].tolist())
    test = idx[(idx["condition"] == cond) & (idx["split"] == "test") & idx["roi_id"].isin(have)]
    # Crops: (N_roi, N_grid, 64, 64); missing slice neighbours flagged unavailable
    crops = np.zeros((len(test), len(grid), C.INPUT_SIZE, C.INPUT_SIZE), np.uint8)
    avail = np.zeros((len(test), len(grid)), bool)
    for i, row in enumerate(test.itertuples(index=False)):
        for g, (factor, value) in enumerate(grid):
            c = perturbed_crop(args.data_root, row, factor, value)
            if c is not None:
                crops[i, g], avail[i, g] = c, True
    np.savez_compressed(res / f"test_crops_{cond}.npz", roi_id=test["roi_id"].values, crops=crops, avail=avail)
    print(f"{cond}: {len(test)} test ROIs x {len(grid)} perturbations "
          f"({(~avail).sum()} unavailable slice offsets)")

    flat = crops.reshape(-1, C.INPUT_SIZE, C.INPUT_SIZE)
    for arch in C.MODEL_CONFIGS:
        for seed in seeds_used[f"{arch}/{cond}"]:
            ckpt = work / "models" / (run_name(arch, cond, seed) + ".pt")
            model = build_model(arch, cond, pretrained=False)
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            model.to(device).eval()  # weights frozen from here on
            probs = []
            with torch.no_grad():
                for s in range(0, len(flat), 512):
                    xb = to_tensor_batch(flat[s:s + 512]).to(device)
                    probs.append(torch.softmax(model(xb).float(), 1).cpu().numpy())
            probs = np.concatenate(probs).reshape(len(test), len(grid), len(C.GRADES))
            for g, (factor, value) in enumerate(grid):
                ok = avail[:, g]
                frames.append(pd.DataFrame(dict(
                    roi_id=test["roi_id"].values[ok], study_id=test["study_id"].values[ok],
                    condition=cond, level=test["level"].values[ok], label=test["label"].values[ok],
                    arch=arch, seed=seed, factor=factor, value=value,
                    pred=probs[ok, g].argmax(1),
                    p0=probs[ok, g, 0], p1=probs[ok, g, 1], p2=probs[ok, g, 2])))
            print(f"  predicted {arch} seed{seed}")

out = pd.concat(frames, ignore_index=True)
out.to_csv(res / "predictions.csv.gz", index=False)
print(f"\nWrote {len(out)} predictions to {res / 'predictions.csv.gz'}")
