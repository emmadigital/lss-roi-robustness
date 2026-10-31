"""Step 1: build one table of ROIs (one row per study x condition x level) and split it.

Output: <work>/index.csv with columns
  roi_id, study_id, series_id, instance_number, x, y, condition, level, label, split

Usage:
    python 01_build_index.py --data-root ~/data/rsna2024 --work ~/lss-work
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", required=True)
ap.add_argument("--work", required=True)
args = ap.parse_args()
root, work = Path(args.data_root), Path(args.work)
work.mkdir(parents=True, exist_ok=True)

labels = pd.read_csv(root / C.LABELS_CSV)
coords = pd.read_csv(root / C.COORDS_CSV)
series = pd.read_csv(root / C.SERIES_CSV)
coords = coords.merge(series, on=["study_id", "series_id"], how="left")
labels = labels.set_index("study_id")

rows = []
log = []
for key, (coord_name, series_desc) in C.CONDITIONS.items():
    c = coords[coords["condition"] == coord_name]
    n_all = len(c)
    c = c[c["series_description"] == series_desc]   # condition-specific sequence
    n_seq = len(c)
    # Keep one coordinate per study x level (first row), so each ROI counts once.
    c = c.sort_values(["study_id", "level", "series_id", "instance_number"])
    c = c.drop_duplicates(["study_id", "level"], keep="first")
    for _, r in c.iterrows():
        col = f"{key}_{r['level'].lower().replace('/', '_')}"
        grade = labels.at[r["study_id"], col] if r["study_id"] in labels.index else np.nan
        if pd.isna(grade):
            continue
        rows.append(dict(study_id=int(r["study_id"]), series_id=int(r["series_id"]),
                         instance_number=int(r["instance_number"]), x=float(r["x"]), y=float(r["y"]),
                         condition=key, level=r["level"], label=C.GRADE_TO_INT[grade]))
    log.append((key, n_all, n_seq, len(c)))

idx = pd.DataFrame(rows)

# Study-level split: every ROI of a study goes to the same partition.
studies = np.array(sorted(idx["study_id"].unique()))
rng = np.random.default_rng(C.SPLIT_SEED)
rng.shuffle(studies)
n_tr = int(round(C.SPLIT_FRACTIONS[0] * len(studies)))
n_va = int(round(C.SPLIT_FRACTIONS[1] * len(studies)))
split = {s: "train" for s in studies[:n_tr]}
split.update({s: "val" for s in studies[n_tr:n_tr + n_va]})
split.update({s: "test" for s in studies[n_tr + n_va:]})
idx["split"] = idx["study_id"].map(split)
idx.insert(0, "roi_id", np.arange(len(idx)))
idx.to_csv(work / "index.csv", index=False)

print("condition                          coords  on-sequence  kept(1 per study x level)")
for key, a, b, k in log:
    print(f"{key:34s} {a:6d} {b:12d} {k:10d}")
print(f"\nROIs with a grade: {len(idx)} from {len(studies)} studies")
print(idx.groupby(["split"])["study_id"].nunique().rename("studies").to_string())
print("\nGrade counts by condition (0=Normal/Mild, 1=Moderate, 2=Severe):")
print(pd.crosstab(idx["condition"], idx["label"]).to_string())
print(f"\nWrote {work / 'index.csv'}")
