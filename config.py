"""Central configuration for the ROI-placement robustness study.

Everything an examiner might ask "where did this number come from?" about lives here.
Freeze this file (commit + tag) before running 04_perturb_predict.py.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# RSNA 2024 LumbarDISC file layout (Kaggle competition download)
# ---------------------------------------------------------------------------
LABELS_CSV = "train.csv"
COORDS_CSV = "train_label_coordinates.csv"
SERIES_CSV = "train_series_descriptions.csv"
IMAGES_DIR = "train_images"  # train_images/<study_id>/<series_id>/<instance_number>.dcm

GRADES = ["Normal/Mild", "Moderate", "Severe"]  # ordinal 0, 1, 2
GRADE_TO_INT = {g: i for i, g in enumerate(GRADES)}

LEVELS = ["L1/L2", "L2/L3", "L3/L4", "L4/L5", "L5/S1"]

# condition key -> (name in coordinates CSV, series description used, Trinc et al. 2026)
CONDITIONS = {
    "spinal_canal_stenosis": ("Spinal Canal Stenosis", "Sagittal T2/STIR"),
    "left_neural_foraminal_narrowing": ("Left Neural Foraminal Narrowing", "Sagittal T1"),
    "right_neural_foraminal_narrowing": ("Right Neural Foraminal Narrowing", "Sagittal T1"),
    "left_subarticular_stenosis": ("Left Subarticular Stenosis", "Axial T2"),
    "right_subarticular_stenosis": ("Right Subarticular Stenosis", "Axial T2"),
}

# ---------------------------------------------------------------------------
# Split (study level, so no patient is in two partitions)
# ---------------------------------------------------------------------------
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)  # train, val, test
SPLIT_SEED = 42  # one fixed split; model variation comes from TRAIN_SEEDS

# ---------------------------------------------------------------------------
# ROI construction (Trinc et al. 2026, Sensors 26:6810, Sec. 3.2)
# ---------------------------------------------------------------------------
CROP_FRACTION = 0.125  # 12.5% of native image width and height
INPUT_SIZE = 64        # resized model input (64 x 64)
WINDOW_PERCENTILES = (1.0, 99.0)  # intensity window per slice -> 8-bit
# Deviation from Trinc (state in thesis): out-of-image areas are zero-padded so
# every crop keeps the same physical field of view, instead of clipping the crop.
PAD_OUT_OF_BOUNDS = True

# ---------------------------------------------------------------------------
# Models: configurations selected by Trinc et al. 2026 (public best-config files,
# nas_best_convnext_2d.json and nas_best_maxvit_2d.json). Cite the paper, not the code.
# head_hidden=None means the hidden width equals the backbone feature width.
# ---------------------------------------------------------------------------
MODEL_CONFIGS = {
    "convnext": {
        "spinal_canal_stenosis":            dict(variant="convnext_small", lr=8e-4, wd=0.0,  head_depth=3, head_hidden=None, dropout=0.1, act="gelu"),
        "left_neural_foraminal_narrowing":  dict(variant="convnext_small", lr=8e-4, wd=0.0,  head_depth=2, head_hidden=None, dropout=0.1, act="relu"),
        "right_neural_foraminal_narrowing": dict(variant="convnext_small", lr=8e-4, wd=0.01, head_depth=4, head_hidden=None, dropout=0.1, act="relu"),
        "left_subarticular_stenosis":       dict(variant="convnext_small", lr=8e-4, wd=0.05, head_depth=2, head_hidden=None, dropout=0.2, act="relu"),
        "right_subarticular_stenosis":      dict(variant="convnext_small", lr=1.6e-3, wd=0.05, head_depth=4, head_hidden=None, dropout=0.2, act="gelu"),
    },
    "maxvit": {
        "spinal_canal_stenosis":            dict(variant="maxvit_tiny_tf_224",  lr=8e-4,   wd=0.005, head_depth=3, head_hidden=128, dropout=0.1, act="gelu"),
        "left_neural_foraminal_narrowing":  dict(variant="maxvit_small_tf_224", lr=1.2e-3, wd=0.0,   head_depth=2, head_hidden=128, dropout=0.1, act="gelu"),
        "right_neural_foraminal_narrowing": dict(variant="maxvit_small_tf_224", lr=5e-5,   wd=0.1,   head_depth=2, head_hidden=512, dropout=0.1, act="gelu"),
        "left_subarticular_stenosis":       dict(variant="maxvit_small_tf_224", lr=2.4e-3, wd=0.05,  head_depth=2, head_hidden=128, dropout=0.1, act="gelu"),
        "right_subarticular_stenosis":      dict(variant="maxvit_small_tf_224", lr=1e-4,   wd=0.1,   head_depth=2, head_hidden=512, dropout=0.1, act="gelu"),
    },
}

BATCH_SIZE = 128
MAX_EPOCHS = 50
EARLY_STOP_PATIENCE = 5   # epochs without improvement, as in Trinc et al.
# Checkpoint selection metric. Deviation from Trinc et al. (who used validation accuracy):
# in pilot runs, accuracy after one epoch equalled the normal/mild share (0.880 vs 0.877
# spinal canal; 0.779 vs 0.778 left foraminal), so accuracy-based selection can favour
# models that never predict "severe". QWK matches the secondary endpoint and benchmark.
EARLY_STOP_METRIC = "qwk"  # "qwk" or "acc"
# Added after training run v1 (30 Oct 2026): with Trinc's peak learning rates and no warm-up,
# 21 of 25 ConvNeXt runs collapsed to predicting normal/mild only (training loss stuck at the
# class-prior entropy, ~0.64), depending on the seed. Applied to BOTH architectures.
WARMUP_EPOCHS = 2          # linear warm-up from 0 to the configured peak lr, then cosine decay
GRAD_CLIP_NORM = 1.0       # max gradient norm per optimiser step (None to disable)
# Collapse rule (fixed 31 Oct 2026, before any test-set prediction): a run is collapsed if its
# validation QWK is 0 in >= 3 epochs after warm-up. Collapsed runs are moved to
# models/collapsed/ (never deleted), logged in models/collapse_log.csv, and replaced with the
# next seed under identical settings, until each model has len(TRAIN_SEEDS) valid runs.
COLLAPSE_ZERO_QWK_EPOCHS = 3
MAX_EXTRA_SEEDS = 10
TRAIN_SEEDS = [1, 2, 3, 4, 5]  # five valid runs per model x condition (set after the timing pilot)

# ---------------------------------------------------------------------------
# Perturbation grid (protocol Sec. 5). Unperturbed = ("none", 0).
# ---------------------------------------------------------------------------
TRANSLATION_MM = [2, 5, 10]        # applied as +/- along x and along y
SCALE_FACTORS = [0.8, 0.9, 1.1, 1.2]
SLICE_OFFSETS = [-2, -1, 1, 2]


def perturbation_grid() -> list[tuple[str, float]]:
    """All (factor, value) pairs, unperturbed first."""
    grid: list[tuple[str, float]] = [("none", 0.0)]
    for mm in TRANSLATION_MM:
        for sign in (-1, 1):
            grid.append(("shift_x_mm", float(sign * mm)))
            grid.append(("shift_y_mm", float(sign * mm)))
    grid += [("scale", float(s)) for s in SCALE_FACTORS]
    grid += [("slice", float(k)) for k in SLICE_OFFSETS]
    return grid


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 2026
# Safe error budget (protocol amendment, 31 Oct 2026, fixed after step 04 and before step 05,
# i.e. before any test-set metric was computed). Replaces the planned external inter-reader
# benchmark: we did not identify a published inter-reader QWK on the same three-grade,
# per-condition scale with stated quadratic weighting. The closest source (Speciale et al.
# 2002, Spine, doi:10.1097/00007632-200205150-00014; weighted kappa 0.40 among radiologists, weighting unstated, n = 15) is
# reported in the Discussion as context only.
# Rule: drop = mean over seeds of (unperturbed test QWK - perturbed test QWK), per
# architecture x condition. A perturbation is within budget if drop <= margin (point
# estimate; the patient-level bootstrap 95% CI is reported and flagged if it crosses the
# margin). Translations: worst of the four directions (+/-x, +/-y) at each distance; the safe
# budget is the largest distance at which it and every smaller distance are within margin.
# Scale factors and slice offsets: pass/fail per level.
SAFE_QWK_DROP = 0.10              # primary margin
SAFE_QWK_DROP_SENSITIVITY = 0.05  # sensitivity analysis
FIGURE3_ORDER_SEED = 7  # fixed random order for picking example cases (protocol Sec. 8)
