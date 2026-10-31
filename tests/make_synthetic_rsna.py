"""Make a tiny fake dataset in the RSNA 2024 LumbarDISC layout, for testing the pipeline
without the real data. The images are noise with a dark disc whose size encodes the grade,
so a model can learn something. NOT for any result.

    python tests/make_synthetic_rsna.py --out /tmp/fake_rsna --studies 40
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--studies", type=int, default=40)
args = ap.parse_args()
out = Path(args.out)
rng = np.random.default_rng(0)

SERIES = {"Sagittal T1": 9, "Sagittal T2/STIR": 9, "Axial T2": 15}  # slices per series


def write_dcm(path: Path, img: np.ndarray, inst: int, spacing: float) -> None:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "MR"
    ds.InstanceNumber = inst
    ds.Rows, ds.Columns = img.shape
    ds.PixelSpacing = [spacing, spacing]
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit, ds.PixelRepresentation = 15, 0
    ds.PixelData = img.astype(np.uint16).tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), enforce_file_format=True)


label_rows, coord_rows, series_rows = [], [], []
for s in range(args.studies):
    study = 1000 + s
    size = int(rng.choice([256, 320]))
    spacing = float(rng.choice([0.6, 0.8]))
    grades = {f"{k}_{lv.lower().replace('/', '_')}": int(rng.choice(3, p=[0.6, 0.25, 0.15]))
              for k in C.CONDITIONS for lv in C.LEVELS}
    label_rows.append({"study_id": study, **{c: C.GRADES[g] for c, g in grades.items()}})
    for j, (desc, nsl) in enumerate(SERIES.items()):
        series = study * 10 + j
        series_rows.append(dict(study_id=study, series_id=series, series_description=desc))
        targets = []  # (instance, x, y, grade, condition_name, level)
        for key, (cname, cdesc) in C.CONDITIONS.items():
            if cdesc != desc:
                continue
            for li, lv in enumerate(C.LEVELS):
                inst = int(rng.integers(3, nsl - 2)) if desc != "Axial T2" else 2 + li * 2 + ("right" in key)
                x = size * (0.35 + 0.3 * ("right" in key)) + rng.normal(0, 3)
                y = size * (0.2 + 0.15 * li)
                g = grades[f"{key}_{lv.lower().replace('/', '_')}"]
                targets.append((inst, x, y, g, cname, lv))
                coord_rows.append(dict(study_id=study, series_id=series, instance_number=inst,
                                       condition=cname, level=lv, x=round(x, 2), y=round(y, 2)))
        for inst in range(1, nsl + 1):
            img = rng.normal(800, 120, (size, size))
            yy, xx = np.mgrid[:size, :size]
            for (ti, x, y, g, _, _) in targets:
                if abs(ti - inst) <= 1:  # visible on the target slice and its neighbours
                    r = size * 0.025 * (1 + g)
                    img[(xx - x) ** 2 + (yy - y) ** 2 < r ** 2] -= 500 * (1 - 0.4 * abs(ti - inst))
            write_dcm(out / C.IMAGES_DIR / str(study) / str(series) / f"{inst}.dcm",
                      np.clip(img, 0, 4000), inst, spacing)

pd.DataFrame(label_rows).to_csv(out / C.LABELS_CSV, index=False)
pd.DataFrame(coord_rows).to_csv(out / C.COORDS_CSV, index=False)
pd.DataFrame(series_rows).to_csv(out / C.SERIES_CSV, index=False)
print(f"Synthetic dataset with {args.studies} studies written to {out}")
