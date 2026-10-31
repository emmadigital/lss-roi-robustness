"""Step 8 (descriptive, added after step 05): split counts and image geometry.

Not part of the frozen analysis plan. Reproduces the numbers reported in the protocol:
  1. Grade counts per split and condition, and studies per split      (section 4.1)
  2. Orientation of the axial (subarticular) test series              (section 6, in-plane shifts)
  3. Crop size in mm, slice spacing, and each shift as % of crop width (section 4.4)

Reads index.csv and DICOM headers only (no pixel data); changes no existing file.

Usage:
    python 08_geometry_check.py --data-root ~/data/rsna2024 --work ~/lss-work

Writes <work>/results/geometry_check.txt (everything printed) and
       <work>/results/geometry_by_study.csv (one row per test study x condition).
"""
from __future__ import annotations

import argparse
import collections
import io
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", required=True)
ap.add_argument("--work", required=True)
args = ap.parse_args()
work, res = Path(args.work), Path(args.work) / "results"
res.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200)

idx = pd.read_csv(work / "index.csv")


def header(r):
    path = Path(args.data_root) / C.IMAGES_DIR / str(r.study_id) / str(r.series_id) / f"{r.instance_number}.dcm"
    return pydicom.dcmread(path, stop_before_pixels=True)


buf = io.StringIO()
with redirect_stdout(buf):
    print("1. Grade counts per split and condition (ROIs)")
    counts = pd.crosstab([idx["split"], idx["condition"]], idx["label"]).rename(
        columns={i: g for i, g in enumerate(C.GRADES)})
    counts["total"] = counts.sum(axis=1)
    print(counts.to_string())
    print("\nStudies per split:")
    print(idx.groupby("split")["study_id"].nunique().to_string())
    print(f"Total ROIs: {len(idx)}; total studies: {idx['study_id'].nunique()}")

    test = idx[idx["split"] == "test"].drop_duplicates(["condition", "study_id"])
    rows, orient = [], collections.Counter()
    for r in test.itertuples():
        ds = header(r)
        ps = [float(v) for v in ds.PixelSpacing]
        gap = getattr(ds, "SpacingBetweenSlices", None) or getattr(ds, "SliceThickness", None)
        rows.append(dict(condition=r.condition, study_id=r.study_id, series_id=r.series_id,
                         pixel_row_mm=ps[0], pixel_col_mm=ps[1], rows=int(ds.Rows), cols=int(ds.Columns),
                         crop_w_mm=C.CROP_FRACTION * ds.Columns * ps[1],
                         crop_h_mm=C.CROP_FRACTION * ds.Rows * ps[0],
                         slice_mm=float(gap) if gap is not None else np.nan,
                         slice_source="SpacingBetweenSlices" if getattr(ds, "SpacingBetweenSlices", None)
                         else "SliceThickness"))
        if "subarticular" in r.condition:
            iop = getattr(ds, "ImageOrientationPatient", None)
            orient[tuple(round(float(v)) for v in iop[:3]) if iop is not None else "missing"] += 1
    geo = pd.DataFrame(rows)
    geo.to_csv(res / "geometry_by_study.csv", index=False)

    print("\n2. Axial (subarticular) test series: image row direction (ImageOrientationPatient[:3])")
    print("   (1, 0, 0) = image x runs towards the patient's left, i.e. patient's left on the image right")
    for k, v in orient.items():
        print(f"   {k}: {v} series-condition pairs")

    print("\n3. Test-set geometry by condition (median across studies)")
    t = geo.groupby("condition")[["pixel_col_mm", "crop_w_mm", "crop_h_mm", "slice_mm"]].median().round(1)
    for mm in C.TRANSLATION_MM:
        t[f"{mm}mm_pct_of_crop"] = (100 * mm / t["crop_w_mm"]).round(0)
    for s in C.SCALE_FACTORS:
        t[f"scale{s:g}_change_mm"] = ((s - 1) * t["crop_w_mm"]).round(1)
    print(t.to_string())
    print("\nIQR of crop width (mm) and slice spacing (mm):")
    print(geo.groupby("condition")[["crop_w_mm", "slice_mm"]].quantile([0.25, 0.75]).round(1).unstack().to_string())
    print("\nSlice spacing taken from:", geo["slice_source"].value_counts().to_dict())

text = buf.getvalue()
print(text)
(res / "geometry_check.txt").write_text(text)
print(f"Wrote {res / 'geometry_check.txt'} and {res / 'geometry_by_study.csv'}")
