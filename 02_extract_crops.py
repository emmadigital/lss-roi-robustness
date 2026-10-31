"""Step 2: extract the unperturbed 64x64 crops for training, validation and test.

Output: <work>/crops/<condition>.npz with arrays roi_id (N,) and crops (N, 64, 64) uint8,
and <work>/crops/qc_<condition>.png (a grid of example crops to eyeball).

Usage:
    python 02_extract_crops.py --data-root ~/data/rsna2024 --work ~/lss-work
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import config as C
from common import perturbed_crop

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", required=True)
ap.add_argument("--work", required=True)
args = ap.parse_args()
work = Path(args.work)
out_dir = work / "crops"
out_dir.mkdir(parents=True, exist_ok=True)

idx = pd.read_csv(work / "index.csv")
for cond in C.CONDITIONS:
    sub = idx[idx["condition"] == cond]
    crops, ids, failed = [], [], 0
    for i, row in enumerate(sub.itertuples(index=False), 1):
        try:
            crops.append(perturbed_crop(args.data_root, row, "none", 0.0))
            ids.append(row.roi_id)
        except Exception as e:  # missing file, missing PixelSpacing ...
            failed += 1
            if failed <= 5:
                print(f"  skip roi {row.roi_id}: {e}")
        if i % 1000 == 0:
            print(f"  {cond}: {i}/{len(sub)}")
    crops = np.stack(crops)
    np.savez_compressed(out_dir / f"{cond}.npz", roi_id=np.array(ids), crops=crops)
    # QC sheet: first 64 crops in an 8 x 8 grid
    k = min(64, len(crops))
    grid = np.zeros((8 * C.INPUT_SIZE, 8 * C.INPUT_SIZE), np.uint8)
    for j in range(k):
        r, c = divmod(j, 8)
        grid[r * C.INPUT_SIZE:(r + 1) * C.INPUT_SIZE, c * C.INPUT_SIZE:(c + 1) * C.INPUT_SIZE] = crops[j]
    cv2.imwrite(str(out_dir / f"qc_{cond}.png"), grid)
    print(f"{cond}: {len(ids)} crops saved, {failed} failed")

print(f"\nDone. Open {out_dir}/qc_*.png and check the crops are centred on the right anatomy.")
