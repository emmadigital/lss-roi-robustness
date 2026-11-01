"""Step 11 (defence demo): "small shift, different grade", live, in about a minute.

Not part of the analysis. Uses the trained models (step 3), the index (step 1) and the
results tables written by 05_analyze.py; it computes no new thesis numbers.

  1. Opens one test MRI slice and draws the expert's box.
  2. Grades the expert-placed crop with a trained model.
  3. Moves the box 2 mm, 5 mm and one slice, and grades each crop again.
  4. Prints the safe-limit table produced by 05_analyze.py (optionally re-runs it).
  5. safety_gate(): a PROTOTYPE rule that passes or stops a box against the safe limit (slide 10).

Usage (defaults: spinal canal stenosis, ConvNeXt, first valid seed):
    python 11_demo.py --data-root ~/data/rsna2024 --work ~/lss-work --pause
    python 11_demo.py ... --roi-id 12345          # reuse the ROI found in a rehearsal
    python 11_demo.py ... --arch maxvit --condition left_subarticular_stenosis

Example choice: unless --roi-id is given, the script walks the test ROIs of the chosen
condition in a fixed random order and stops at the first one where the expert-box grade is
correct and moderate/severe, all four 2 mm shifts keep the grade, and a 5 mm shift and a
one-slice offset change it. So the example is SELECTED to illustrate the effect; step 3
then prints how often the grade changes across the whole test set, from the results tables.

The figure shows RSNA images. It is saved under <work>/demo/ for the live demo only:
do not put it in the thesis, the slides or any shared folder (competition rules).
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config as C
from common import (build_model, dicom_path, get_device, perturbed_crop, read_slice,
                    run_name, series_instances, to_tensor_batch)

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--condition", default="spinal_canal_stenosis", choices=list(C.CONDITIONS))
ap.add_argument("--arch", default="convnext", choices=list(C.MODEL_CONFIGS))
ap.add_argument("--seed", type=int, default=None, help="training seed; default = first valid model on disk")
ap.add_argument("--roi-id", type=int, default=None, help="skip the search and show this test ROI")
ap.add_argument("--max-search", type=int, default=150, help="test ROIs to try when searching")
ap.add_argument("--pause", action="store_true", help="wait for Enter between steps (for presenting)")
ap.add_argument("--no-show", action="store_true", help="save the figure but do not open a window")
ap.add_argument("--rerun-analysis", action="store_true", help="re-run 05_analyze.py in step 4 (takes minutes)")
args = ap.parse_args()

work = Path(args.work)
res = work / "results"
device = get_device()
SHORT = {0: "normal/mild", 1: "moderate", 2: "severe"}
LINE = "-" * 72


def step(n: int, title: str) -> None:
    if args.pause and n > 1:
        input("\n[Enter] for the next step ")
    print(f"\n{LINE}\nSTEP {n}. {title}\n{LINE}")


# ---------------------------------------------------------------------------
# Model and test ROIs
# ---------------------------------------------------------------------------
seeds = sorted(int(p.stem.split("seed")[-1]) for p in (work / "models").glob(f"{args.arch}__{args.condition}__seed*.pt"))
if not seeds:
    sys.exit(f"No trained {args.arch} model for {args.condition} in {work / 'models'}")
seed = args.seed if args.seed is not None else seeds[0]
ckpt = work / "models" / (run_name(args.arch, args.condition, seed) + ".pt")
model = build_model(args.arch, args.condition, pretrained=False)
model.load_state_dict(torch.load(ckpt, map_location="cpu"))
model.to(device).eval()

idx = pd.read_csv(work / "index.csv")
test = idx[(idx["condition"] == args.condition) & (idx["split"] == "test")]


def grade(crops: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Predicted grade and class probabilities for a list of 64x64 crops."""
    with torch.no_grad():
        p = torch.softmax(model(to_tensor_batch(np.stack(crops)).to(device)).float(), 1).cpu().numpy()
    return p.argmax(1), p


# Placements graded for each candidate: expert box, +/-x and +/-y at 2 mm and 5 mm, +/-1 slice
PLACEMENTS = [("none", 0.0)] + [(f, s * mm) for mm in (2, 5) for f in ("shift_x_mm", "shift_y_mm") for s in (-1, 1)] \
             + [("slice", -1.0), ("slice", 1.0)]


def grade_row(row) -> dict | None:
    crops = [perturbed_crop(args.data_root, row, f, v) for f, v in PLACEMENTS]
    if any(c is None for c in crops):  # slice offset off the end of the series
        return None
    pred, prob = grade(crops)
    return {pl: (int(g), pr, c) for pl, g, pr, c in zip(PLACEMENTS, pred, prob, crops)}


def illustrates(row, out: dict) -> bool:
    base = out[("none", 0.0)][0]
    two = [out[(f, s * 2.0)][0] for f in ("shift_x_mm", "shift_y_mm") for s in (-1, 1)]
    five = [out[(f, s * 5.0)][0] for f in ("shift_x_mm", "shift_y_mm") for s in (-1, 1)]
    sl = [out[("slice", v)][0] for v in (-1.0, 1.0)]
    return (base == int(row.label) and base >= 1 and all(g == base for g in two)
            and any(g != base for g in five) and any(g != base for g in sl))


# ---------------------------------------------------------------------------
step(1, "Open one test MRI and show the expert's box")
# ---------------------------------------------------------------------------
if args.roi_id is not None:
    sel = test[test["roi_id"] == args.roi_id]
    if sel.empty:
        sys.exit(f"ROI {args.roi_id} is not a {args.condition} test ROI")
    row = next(sel.itertuples(index=False))
    out = grade_row(row)
    if out is None:
        sys.exit("This ROI is at the edge of its series; pick another")
    how = "given with --roi-id"
else:
    order = test.sample(frac=1.0, random_state=C.FIGURE3_ORDER_SEED)
    row = out = None
    for i, r in enumerate(order.itertuples(index=False)):
        if i >= args.max_search:
            break
        if int(r.label) < 1:
            continue
        o = grade_row(r)
        if o is not None and illustrates(r, o):
            row, out = r, o
            break
    if row is None:
        sys.exit(f"No illustrating ROI in the first {args.max_search} test ROIs; raise --max-search")
    how = f"first matching ROI in a fixed random order (seed {C.FIGURE3_ORDER_SEED}); rerun with --roi-id {row.roi_id}"

img, (row_mm, col_mm) = read_slice(str(dicom_path(args.data_root, row.study_id, row.series_id, int(row.instance_number))))
h, w = img.shape
print(f"Condition : {C.CONDITIONS[args.condition][0]}   level {row.level}   series {C.CONDITIONS[args.condition][1]}")
print(f"Test ROI  : {row.roi_id} ({how})")
print(f"Image     : {w} x {h} pixels, pixel size {col_mm:.2f} x {row_mm:.2f} mm")
print(f"Expert box: centre ({row.x:.0f}, {row.y:.0f}), {C.CROP_FRACTION:.1%} of the image = "
      f"{w * C.CROP_FRACTION * col_mm:.0f} x {h * C.CROP_FRACTION * row_mm:.0f} mm, resized to {C.INPUT_SIZE} x {C.INPUT_SIZE}")
print(f"Expert grade (label): {SHORT[int(row.label)]}")

# ---------------------------------------------------------------------------
step(2, f"Grade the expert-placed crop ({args.arch}, seed {seed})")
# ---------------------------------------------------------------------------
g0, p0, _ = out[("none", 0.0)]
print(f"AI grade: {SHORT[g0].upper()}   (probabilities: normal/mild {p0[0]:.2f}, moderate {p0[1]:.2f}, severe {p0[2]:.2f})")
print("Matches the expert." if g0 == int(row.label) else "Does not match the expert.")

# ---------------------------------------------------------------------------
step(3, "Move the box: 2 mm, 5 mm, one slice")
# ---------------------------------------------------------------------------
# Show the 5 mm direction that changes the grade, and the same direction at 2 mm
d5 = next((f, s) for f in ("shift_y_mm", "shift_x_mm") for s in (1, -1) if out[(f, s * 5.0)][0] != g0)
sl = next(v for v in (1.0, -1.0) if out[("slice", v)][0] != g0)
axis = "up/down (y)" if d5[0] == "shift_y_mm" else "sideways (x)"
show = [("Expert box", ("none", 0.0)), (f"2 mm {axis}", (d5[0], d5[1] * 2.0)),
        (f"5 mm {axis}", (d5[0], d5[1] * 5.0)), (f"{int(sl):+d} slice", ("slice", sl))]
print(f"{'Placement':<20}{'AI grade':<14}{'p(normal/mild, moderate, severe)':<36}")
for name, pl in show:
    g, p, _ = out[pl]
    flag = "" if g == g0 else "  <- grade changed"
    print(f"{name:<20}{SHORT[g]:<14}{p[0]:.2f}  {p[1]:.2f}  {p[2]:.2f}{flag}")
print("All four 2 mm directions kept the grade:",
      [SHORT[out[(f, s * 2.0)][0]] for f in ("shift_x_mm", "shift_y_mm") for s in (-1, 1)])

summ_path = res / "metrics_summary.csv"
if summ_path.exists():
    s = pd.read_csv(summ_path).query("arch == @args.arch and condition == @args.condition")
    def stab(f, v):  # share of test ROIs whose grade did not change, mean over seeds
        r = s[(s["factor"] == f) & (np.isclose(s["value"], v))]
        return float(r["stability_mean"].iloc[0]) if len(r) else math.nan
    print(f"\nHow typical is this? Across all {args.condition.replace('_', ' ')} test ROIs "
          f"({args.arch}, mean of {len(seeds)} seeds), the grade stayed the same in:")
    print(f"  2 mm {axis}: {stab(d5[0], d5[1] * 2.0):.0%}   5 mm {axis}: {stab(d5[0], d5[1] * 5.0):.0%}   "
          f"{int(sl):+d} slice: {stab('slice', sl):.0%}   (from metrics_summary.csv, step 5)")

# Figure: the slice with the boxes, and the four crops the model saw
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

bw, bh = w * C.CROP_FRACTION, h * C.CROP_FRACTION
fig = plt.figure(figsize=(15, 6))
boxes = [(("none", 0.0), "#2FBF71", "-", "expert"), ((d5[0], d5[1] * 2.0), "#F2B705", "--", "2 mm"),
         ((d5[0], d5[1] * 5.0), "#E5484D", "--", "5 mm")]


def draw_boxes(axis, lw):
    for (f, v), col, ls, _ in boxes:
        dx = v / col_mm if f == "shift_x_mm" else 0.0
        dy = v / row_mm if f == "shift_y_mm" else 0.0
        axis.add_patch(Rectangle((row.x + dx - bw / 2, row.y + dy - bh / 2), bw, bh, fill=False, ec=col, lw=lw, ls=ls))


ax = fig.add_axes([0.005, 0.06, 0.25, 0.82])
ax.imshow(img, cmap="gray")
draw_boxes(ax, 1.5)
zr = 1.15 * max(bw, bh)   # zoom window half-width in pixels
ax.add_patch(Rectangle((row.x - zr, row.y - zr), 2 * zr, 2 * zr, fill=False, ec="white", lw=1, ls=":"))
ax.set_title(f"{row.level}: whole slice (dotted = zoom area)", fontsize=9.5)
ax.axis("off")

az = fig.add_axes([0.265, 0.12, 0.21, 0.7])
az.imshow(img, cmap="gray")
draw_boxes(az, 2.8)
az.set_xlim(row.x - zr, row.x + zr); az.set_ylim(row.y + zr, row.y - zr)
az.set_xticks([]); az.set_yticks([])
mm_px = 5.0 / (row_mm if d5[0] == "shift_y_mm" else col_mm)
az.plot([row.x - zr * 0.9, row.x - zr * 0.9 + mm_px], [row.y + zr * 0.9] * 2, color="white", lw=3)
az.text(row.x - zr * 0.9 + mm_px / 2, row.y + zr * 0.76, "5 mm", color="white", ha="center", fontsize=9, fontweight="bold")
az.set_title("Zoom: green = expert, yellow = 2 mm, red = 5 mm", fontsize=9.5)

for k, (name, pl) in enumerate(show):
    g, p, crop = out[pl]
    a = fig.add_axes([0.495 + k * 0.125, 0.25, 0.115, 0.5])
    a.imshow(crop, cmap="gray", vmin=0, vmax=255)
    a.set_title(name, fontsize=10)
    a.set_xlabel(f"{SHORT[g]}\n(p = {p[g]:.2f})", fontsize=11, color="#14213D" if g == g0 else "#E5484D",
                 fontweight="bold")
    a.set_xticks([]); a.set_yticks([])
fig.text(0.495, 0.12, "What the AI sees in each box (64 x 64 pixels) and the grade it gives. Red = grade changed.",
         fontsize=9, color="#4A5568")
fig.suptitle(f"Small shift, different grade  |  {C.CONDITIONS[args.condition][0]}, {args.arch}, "
             f"expert grade: {SHORT[int(row.label)]}", fontsize=12, y=0.98)
(work / "demo").mkdir(exist_ok=True)
fig_path = work / "demo" / f"demo_roi{row.roi_id}.png"
fig.savefig(fig_path, dpi=130)
print(f"\nFigure saved to {fig_path} (RSNA image: do not share).")
if not args.no_show:
    plt.show(block=False)
    plt.pause(0.5)

# ---------------------------------------------------------------------------
step(4, "The safe-limit table (from 05_analyze.py)")
# ---------------------------------------------------------------------------
if args.rerun_analysis:
    subprocess.run([sys.executable, str(Path(__file__).with_name("05_analyze.py")), "--work", str(work)], check=True)
budget_path = res / "safe_budget.csv"
if not budget_path.exists() or not summ_path.exists():
    sys.exit(f"{budget_path} not found: run 05_analyze.py first")
b = pd.read_csv(budget_path).query("role == 'primary'")
print(f"Safe limit = QWK drop <= {C.SAFE_QWK_DROP} versus the model's own expert-box QWK (pre-specified).")
print(f"\n{'Architecture':<13}{'Condition':<34}{'QWK':>6}{'Safe shift':>12}  Scale fails   Slice fails")
for r in b.itertuples(index=False):
    name = "ALL (pooled)" if r.condition == "all" else r.condition.replace("_", " ")
    print(f"{r.arch:<13}{name:<34}{r.qwk_unperturbed:>6.3f}{r.safe_shift_mm:>9.0f} mm  "
          f"{str(r.scale_outside_margin):<13}{r.slice_outside_margin}")

s_all = pd.read_csv(summ_path).query("condition == 'all' and factor != 'none'").copy()
s_all["size"] = s_all["value"].abs()
s_all["kind"] = s_all["factor"].replace({"shift_x_mm": "shift", "shift_y_mm": "shift"})
worst = s_all.groupby(["kind", "size", "arch"])["qwk_drop_mean"].max().unstack("arch")
worst = worst.reindex(sorted(worst.index, key=lambda k: (["shift", "slice", "scale"].index(k[0]), k[1])))
labels = {"shift": "{:g} mm shift (worst direction)", "scale": "box size x{:g}", "slice": "{:g} slice off"}
print(f"\nPooled over conditions, QWK drop (worst case per row):")
print(f"{'Placement error':<32}" + "".join(f"{a:>10}" for a in worst.columns) + "   within 0.10?")
for (kind, size), r in worst.iterrows():
    ok = all(r <= C.SAFE_QWK_DROP)
    print(f"{labels[kind].format(size):<32}" + "".join(f"{v:>10.3f}" for v in r) + f"   {'yes' if ok else 'NO'}")

# ---------------------------------------------------------------------------
step(5, "safety_gate(): PROTOTYPE rule from the safe limit (slide 10), not a validated tool")
# ---------------------------------------------------------------------------
SAFE_SHIFT_MM = 2.0          # largest shift within the margin (thesis: 9 of 10 models)
SAFE_SCALE = (0.8, 1.2)      # every tested scale was within the margin


def safety_gate(shift_x_mm: float = 0.0, shift_y_mm: float = 0.0, scale: float = 1.0,
              slice_offset: int = 0) -> tuple[bool, list[str]]:
    """Accept or reject a box, given its estimated error against the correct placement.

    In use, the error would have to be estimated, for example from the localiser's own
    uncertainty or by comparing two localisers; this prototype takes it as given. The
    combined shift is checked conservatively as a distance, although only single-axis
    shifts were tested.
    """
    reasons = []
    if slice_offset != 0:
        reasons.append(f"wrong slice ({slice_offset:+d}); only the exact slice is safe")
    d = math.hypot(shift_x_mm, shift_y_mm)
    if d > SAFE_SHIFT_MM:
        reasons.append(f"shifted {d:.1f} mm; limit {SAFE_SHIFT_MM:g} mm")
    if not SAFE_SCALE[0] <= scale <= SAFE_SCALE[1]:
        reasons.append(f"box size x{scale:g}; tested safe range x{SAFE_SCALE[0]:g} to x{SAFE_SCALE[1]:g}")
    return not reasons, reasons


examples = [("Expert-like box", dict()),
            ("1.5 mm off, 10% larger", dict(shift_x_mm=1.5, scale=1.1)),
            ("5 mm off", dict(shift_y_mm=5.0)),
            ("Neighbouring slice", dict(slice_offset=1))]
for name, kw in examples:
    ok, why = safety_gate(**kw)
    verdict = "PASS -> AI grade goes to the radiologist as a draft" if ok else "STOP -> re-place the box or read by hand"
    print(f"{name:<26}{verdict}")
    for r in why:
        print(f"{'':<28}{r}")
print("\nDemo finished.")
if not args.no_show and args.pause:
    input("[Enter] to close the figure ")
