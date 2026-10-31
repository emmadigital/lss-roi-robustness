"""Shared helpers: DICOM reading, ROI cropping (with perturbations), model, device."""
from __future__ import annotations

import os
import random
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pydicom

import config as C

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------------------
# DICOM
# ---------------------------------------------------------------------------
def dicom_path(data_root: str | Path, study: int, series: int, instance: int) -> Path:
    return Path(data_root) / C.IMAGES_DIR / str(study) / str(series) / f"{instance}.dcm"


def series_instances(data_root: str | Path, study: int, series: int) -> list[int]:
    """Instance numbers available in a series, in ascending order.

    Slice offsets (+/-k) move along this sorted list, i.e. to the neighbouring
    acquired slice. RSNA files are named <instance_number>.dcm.
    """
    folder = Path(data_root) / C.IMAGES_DIR / str(study) / str(series)
    return sorted(int(p.stem) for p in folder.glob("*.dcm"))


@lru_cache(maxsize=256)
def read_slice(path: str) -> tuple[np.ndarray, tuple[float, float]]:
    """Return (8-bit windowed image, (row_spacing_mm, col_spacing_mm))."""
    ds = pydicom.dcmread(path)
    arr = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    arr = arr * slope + intercept
    lo, hi = np.percentile(arr, C.WINDOW_PERCENTILES)
    if hi <= lo:
        hi = lo + 1.0
    img = ((np.clip(arr, lo, hi) - lo) / (hi - lo) * 255.0).astype(np.uint8)
    spacing = getattr(ds, "PixelSpacing", None)
    if spacing is None or len(spacing) < 2:
        raise ValueError(f"No PixelSpacing in {path}; cannot convert mm to pixels")
    return img, (float(spacing[0]), float(spacing[1]))


# ---------------------------------------------------------------------------
# ROI crop with optional perturbation
# ---------------------------------------------------------------------------
def crop_roi(img: np.ndarray, x: float, y: float, *, dx_px: float = 0.0, dy_px: float = 0.0,
             scale: float = 1.0) -> np.ndarray:
    """Crop a box of CROP_FRACTION x image size centred on (x+dx, y+dy), resize to INPUT_SIZE.

    scale > 1 makes the box larger (more context), < 1 smaller. Out-of-image areas
    are zero-padded (config.PAD_OUT_OF_BOUNDS) so the field of view stays constant.
    """
    h, w = img.shape[:2]
    cw = max(4, int(round(w * C.CROP_FRACTION * scale)))
    ch = max(4, int(round(h * C.CROP_FRACTION * scale)))
    cx, cy = x + dx_px, y + dy_px
    x0 = int(round(cx - cw / 2.0))
    y0 = int(round(cy - ch / 2.0))
    x1, y1 = x0 + cw, y0 + ch
    if C.PAD_OUT_OF_BOUNDS:
        out = np.zeros((ch, cw), dtype=img.dtype)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(w, x1), min(h, y1)
        if sx1 > sx0 and sy1 > sy0:
            out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    else:  # Trinc et al.: clip to the image
        out = img[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    return cv2.resize(out, (C.INPUT_SIZE, C.INPUT_SIZE), interpolation=cv2.INTER_LINEAR)


def perturbed_crop(data_root: str | Path, row, factor: str, value: float) -> np.ndarray | None:
    """Crop one ROI (a row of the index table) under one perturbation.

    Returns None if a slice offset runs past the end of the series.
    """
    instance = int(row.instance_number)
    if factor == "slice":
        insts = series_instances(data_root, row.study_id, row.series_id)
        i = insts.index(instance) + int(value)
        if i < 0 or i >= len(insts):
            return None
        instance = insts[i]
    img, (row_mm, col_mm) = read_slice(str(dicom_path(data_root, row.study_id, row.series_id, instance)))
    dx = dy = 0.0
    scale = 1.0
    if factor == "shift_x_mm":
        dx = value / col_mm   # PixelSpacing[1] = spacing between columns (x direction)
    elif factor == "shift_y_mm":
        dy = value / row_mm   # PixelSpacing[0] = spacing between rows (y direction)
    elif factor == "scale":
        scale = value
    elif factor not in ("none", "slice"):
        raise ValueError(factor)
    return crop_roi(img, float(row.x), float(row.y), dx_px=dx, dy_px=dy, scale=scale)


def to_tensor_batch(crops: np.ndarray):
    """uint8 (N, 64, 64) -> float tensor (N, 3, 64, 64), ImageNet-normalised."""
    import torch
    x = crops.astype(np.float32)[:, None, :, :] / 255.0
    x = np.repeat(x, 3, axis=1)
    x = (x - IMAGENET_MEAN[None, :, None, None]) / IMAGENET_STD[None, :, None, None]
    return torch.from_numpy(x)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model(arch: str, condition: str, pretrained: bool = True):
    import timm
    import torch.nn as nn

    cfg = C.MODEL_CONFIGS[arch][condition]
    kwargs = dict(pretrained=pretrained, num_classes=0)
    if arch == "maxvit":
        kwargs["img_size"] = C.INPUT_SIZE  # timm resizes the relative-position tables
    backbone = timm.create_model(cfg["variant"], **kwargs)
    feat = backbone.num_features
    hidden = cfg["head_hidden"] or feat
    act = nn.GELU if cfg["act"] == "gelu" else nn.ReLU
    layers, d_in = [], feat
    for _ in range(cfg["head_depth"] - 1):  # head_depth counts the final linear layer
        layers += [nn.Linear(d_in, hidden), act(), nn.Dropout(cfg["dropout"])]
        d_in = hidden
    layers.append(nn.Linear(d_in, len(C.GRADES)))
    return nn.Sequential(backbone, *layers)


def get_device():
    import torch
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def run_name(arch: str, condition: str, seed: int) -> str:
    return f"{arch}__{condition}__seed{seed}"
