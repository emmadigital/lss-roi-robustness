"""Step 13 (defence demo, EXPLORATORY): the safety gate stopping a missed severe case.

The "safety gate" is a rule, not a detector: only boxes within the thesis's safe limit
(shift <= 2 mm, box size +/-20%, exact slice) are passed to the AI for grading.

Companion to 11_demo.py and 12_simulate_check.py. No new numbers for the thesis.

Story, on one real test scan:
  1. Expert box on the correct slice: the AI grades SEVERE, like the radiologist.
  2. The box-placing software picks the neighbouring slice (it does so in 27% of spinal canal
     cases): the AI now grades normal/mild -> a missed severe stenosis, graded silently.
  3. safety_gate() rejects the wrong-slice box; it is re-placed on the correct slice and the AI
     grades SEVERE again.
  4. How often this happens: missed-severe rates from 12_simulate_check.py for this condition.

Usage:
    python 13_demo_check.py --data-root ~/data/rsna2024 --work ~/lss-work --pause
    python 13_demo_check.py ... --condition left_subarticular_stenosis
    python 13_demo_check.py ... --roi-id 12345            # reuse a case found in a rehearsal

Example choice: the script walks the SEVERE test ROIs of the condition in a fixed random order
and stops at the first one where the expert-box grade is severe and a one-slice offset gives
normal/mild (if none, moderate). The example is SELECTED to illustrate; step 4 gives the rates.
Assumption, as in 12_simulate_check.py: the gate is told the true slice error; no detector
was built. The figure shows RSNA images: live demo only, never in the thesis or slides.
"""
from __future__ import annotations

import argparse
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
ap.add_argument("--seed", type=int, default=None, help="training seed; default = try each valid model in turn")
ap.add_argument("--roi-id", type=int, default=None)
ap.add_argument("--pause", action="store_true")
ap.add_argument("--no-show", action="store_true")
args = ap.parse_args()

work = Path(args.work)
device = get_device()
SHORT = {0: "normal/mild", 1: "moderate", 2: "severe"}
GCOL = ["#2F9E6E", "#E0A526", "#D64545"]
LINE = "-" * 72


def step(n: int, title: str) -> None:
    if args.pause and n > 1:
        input("\n[Enter] for the next step ")
    print(f"\n{LINE}\nSTEP {n}. {title}\n{LINE}")


def safety_gate(shift_x_mm=0.0, shift_y_mm=0.0, scale=1.0, slice_offset=0):
    """PROTOTYPE safety gate: pass or stop a box against the safe limit (same rule as 11_demo.py)."""
    reasons = []
    if slice_offset != 0:
        reasons.append(f"wrong slice ({slice_offset:+d}); only the exact slice is safe")
    if np.hypot(shift_x_mm, shift_y_mm) > 2.0:
        reasons.append(f"shifted {np.hypot(shift_x_mm, shift_y_mm):.1f} mm; limit 2 mm")
    if not 0.8 <= scale <= 1.2:
        reasons.append(f"box size x{scale:g}; safe range x0.8 to x1.2")
    return not reasons, reasons


seeds = sorted(int(p.stem.split("seed")[-1]) for p in (work / "models").glob(f"{args.arch}__{args.condition}__seed*.pt"))
if not seeds:
    sys.exit(f"No trained {args.arch} model for {args.condition} in {work / 'models'}")
if args.seed is not None:
    seeds = [args.seed]
models = {}


def get_model(seed: int):
    if seed not in models:
        m = build_model(args.arch, args.condition, pretrained=False)
        m.load_state_dict(torch.load(work / "models" / (run_name(args.arch, args.condition, seed) + ".pt"), map_location="cpu"))
        models[seed] = m.to(device).eval()
    return models[seed]


def grade(model, crops):
    with torch.no_grad():
        p = torch.softmax(model(to_tensor_batch(np.stack(crops)).to(device)).float(), 1).cpu().numpy()
    return p.argmax(1), p


idx = pd.read_csv(work / "index.csv")
test = idx[(idx["condition"] == args.condition) & (idx["split"] == "test")]
cands = test[test["roi_id"] == args.roi_id] if args.roi_id is not None else \
    test[test["label"] == 2].sample(frac=1.0, random_state=C.FIGURE3_ORDER_SEED)
if cands.empty:
    sys.exit("No matching test ROI")

found = None
for target in (0, 1):            # first look for severe -> normal/mild, then severe -> moderate
    for seed in seeds:
        model = get_model(seed)
        for row in cands.itertuples(index=False):
            crops = [perturbed_crop(args.data_root, row, f, v) for f, v in [("none", 0.0), ("slice", -1.0), ("slice", 1.0)]]
            if any(c is None for c in crops):
                continue
            pred, prob = grade(model, crops)
            if args.roi_id is not None or (pred[0] == 2 and target in pred[1:]):
                k = (1 + int(np.argmin(pred[1:]))) if args.roi_id is not None else 1 + list(pred[1:]).index(target)
                found = (row, seed, crops, pred, prob, k)
                break
        if found:
            break
    if found:
        break
if not found:
    sys.exit("No example found for this condition and model; try --arch maxvit or another --condition")
row, seed, crops, pred, prob, k = found
offset = -1 if k == 1 else 1

# ---------------------------------------------------------------------------
step(1, "Expert box on the correct slice")
# ---------------------------------------------------------------------------
img, (row_mm, col_mm) = read_slice(str(dicom_path(args.data_root, row.study_id, row.series_id, int(row.instance_number))))
insts = series_instances(args.data_root, row.study_id, row.series_id)
wrong_inst = insts[insts.index(int(row.instance_number)) + offset]
img_w, _ = read_slice(str(dicom_path(args.data_root, row.study_id, row.series_id, wrong_inst)))
print(f"Condition : {C.CONDITIONS[args.condition][0]}, level {row.level}, test ROI {row.roi_id}"
      f"{'' if args.roi_id is not None else f' (rerun with --roi-id {row.roi_id} --seed {seed})'}")
print(f"Expert grade (radiologist): {SHORT[int(row.label)].upper()}")
print(f"AI grade, expert box ({args.arch}, seed {seed}): {SHORT[pred[0]].upper()}   "
      f"p = {prob[0, 0]:.2f} / {prob[0, 1]:.2f} / {prob[0, 2]:.2f} (normal-mild / moderate / severe)")

# ---------------------------------------------------------------------------
step(2, f"The software picks the neighbouring slice ({offset:+d}), no safety gate")
# ---------------------------------------------------------------------------
print(f"AI grade, wrong slice: {SHORT[pred[k]].upper()}   "
      f"p = {prob[k, 0]:.2f} / {prob[k, 1]:.2f} / {prob[k, 2]:.2f}")
if int(row.label) == 2 and pred[k] < 2:
    print(f"-> A SEVERE stenosis reported as {SHORT[pred[k]]}. Without a safety gate this grade goes out silently.")

# ---------------------------------------------------------------------------
step(3, "With the safety gate (prototype)")
# ---------------------------------------------------------------------------
ok, why = safety_gate(slice_offset=offset)
print("Safe limit from the thesis (Table 4.5): shift within 2 mm, box size within +/-20%, exact slice only.")
print(f"  This box: shift 0 mm -> pass | size x1.0 -> pass | slice {offset:+d} -> FAIL")
print(f"safety_gate(slice_offset={offset:+d}) -> {'PASS' if ok else 'STOP'}: {'; '.join(why)}")
print(f"Box re-placed on the correct slice -> AI grade: {SHORT[pred[0]].upper()}  "
      f"({'matches' if pred[0] == int(row.label) else 'does not match'} the radiologist)")
print("Assumption: the gate is told the slice error; a real system would need a detector for it.")

# ---------------------------------------------------------------------------
step(4, "How often, across the whole test set (12_simulate_check.py)")
# ---------------------------------------------------------------------------
sim = work / "results" / "check_simulation.csv"
if sim.exists():
    s = pd.read_csv(sim).query("condition == @args.condition and arch == @args.arch").set_index("scenario")
    A, B = s.loc["A  expert box"], s.loc["B  localiser, no check"]
    C100, C90 = s.loc["C  check 100%, re-placed"], s.loc["C  check 90%, re-placed"]
    mix = "published for spinal canal" if args.condition == "spinal_canal_stenosis" else \
        "ASSUMED: the spinal canal rate, borrowed"
    print(f"Imagine the software places 100 boxes ({mix}):")
    print(f"  71 land on the right slice, 29 on a wrong slice.\n")
    print(f"{'':<32}{'Wrong slices graded':>21}{'Wrong grades':>14}{'Severe cases missed':>21}")
    print(f"{'':<32}{'(of 100 boxes)':>21}{'(of 100)':>14}{'(of 100 severe)':>21}")
    for name, r in [("Expert box (reference)", A), ("Software, NO safety gate", B),
                    ("Software + safety gate", C100), ("Software + gate, 90% caught", C90)]:
        print(f"  {name:<30}{r['wrong_slice_unchecked'] * 100:>21.0f}{(1 - r['acc']) * 100:>14.1f}"
              f"{r['missed_severe'] * 100:>21.1f}")
    extra = (A["acc"] - B["acc"]) * 100
    print(f"\nWithout a safety gate, the 29 wrong-slice boxes add about {extra:.1f} wrong grades per 100.")
    print(f"The safety gate sends those 29 boxes back, so the extra wrong grades disappear "
          f"({(A['acc'] - C90['acc']) * 100:.1f} left if it catches 90%).")
    if B["missed_severe"] > A["missed_severe"] + 0.005:
        print(f"Severe cases missed rise from {A['missed_severe']:.1%} to {B['missed_severe']:.1%} without the gate, "
              f"and return to {C100['missed_severe']:.1%} with it.")
    else:
        print("For this condition, wrong slices mostly cause over-calls, not misses, so on average missed severe "
              "cases do not rise;\nthe case shown is one of the misses. For the miss story, run "
              "--condition left_subarticular_stenosis.")
else:
    print("Run 12_simulate_check.py --all-conditions first to show the rates here.")

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

h, w = img.shape
bw, bh = w * C.CROP_FRACTION, h * C.CROP_FRACTION
lab = int(row.label)
fig = plt.figure(figsize=(15, 7))
fig.suptitle(f"Does the safety gate change the report?  |  {C.CONDITIONS[args.condition][0]} {row.level}  |  "
             f"radiologist: {SHORT[lab]}  |  {args.arch}", fontsize=13, y=0.985)
for j, (im, title, col) in enumerate([(img, "Correct slice (expert's box)", "#2FBF71"),
                                      (img_w, f"Next slice ({offset:+d}), software's pick", "#E5484D")]):
    ax = fig.add_axes([0.005 + j * 0.2, 0.12, 0.19, 0.72])
    ax.imshow(im, cmap="gray")
    ax.add_patch(Rectangle((row.x - bw / 2, row.y - bh / 2), bw, bh, fill=False, ec=col, lw=2.2,
                           ls="-" if j == 0 else "--"))
    ax.set_title(title, fontsize=9.5)
    ax.axis("off")


def crop_ax(pos, crop, col, ls):
    a = fig.add_axes(pos)
    a.imshow(crop, cmap="gray", vmin=0, vmax=255)
    for sp in a.spines.values():
        sp.set_edgecolor(col); sp.set_linewidth(3); sp.set_linestyle(ls)
    a.set_xticks([]); a.set_yticks([])
    return a


def bars_ax(pos, p, g):
    b = fig.add_axes(pos)
    ys = [2, 1, 0]   # rows: normal/mild, moderate, severe (top to bottom)
    b.barh(ys, p, color=["#14213D" if gi == g else "#C9D3E0" for gi in range(3)])
    names = [SHORT[gi] + (" \u25c0" if gi == lab else "") for gi in range(3)]
    b.set_yticks(ys, names, fontsize=8.5)
    b.get_yticklabels()[lab].set_fontweight("bold")
    b.set_xlim(0, 1); b.tick_params(axis="x", labelsize=7.5)
    for yy, v in zip([2, 1, 0], p):
        if v > 0.6:
            b.text(v - 0.02, yy, f"{v:.2f}", va="center", ha="right", fontsize=8.5, color="white", fontweight="bold")
        else:
            b.text(v + 0.02, yy, f"{v:.2f}", va="center", fontsize=8.5)
    for s_ in ("top", "right"):
        b.spines[s_].set_visible(False)
    ok_g = g == lab
    verdict = "correct" if ok_g else ("severe MISSED" if lab == 2 and g == 0 else "wrong grade")
    b.set_title(f"AI report: {SHORT[g]} ({verdict})", fontsize=10.5, fontweight="bold",
                color="#2F9E6E" if ok_g else "#D64545")
    return b


# Row 1: without the safety gate
fig.text(0.425, 0.88, "WITHOUT the safety gate", fontsize=12, fontweight="bold", color="#D64545")
crop_ax([0.425, 0.5, 0.12, 0.33], crops[k], "#E5484D", "--").set_title("Wrong-slice box", fontsize=9.5)
fig.text(0.62, 0.665, "graded\nsilently  \u2192", ha="center", va="center", fontsize=10.5, color="#4A5568")
bars_ax([0.79, 0.53, 0.18, 0.24], prob[k], pred[k])

# Row 2: with the safety gate
fig.text(0.425, 0.43, "WITH the safety gate", fontsize=12, fontweight="bold", color="#2F9E6E")
a = crop_ax([0.425, 0.06, 0.12, 0.33], crops[k], "#E5484D", "--")
a.set_title("Wrong-slice box", fontsize=9.5)
a.text(32, 32, "STOPPED", ha="center", va="center", fontsize=12, fontweight="bold", color="white", rotation=20,
       bbox=dict(boxstyle="round", fc="#D64545", ec="none", alpha=0.9))
fig.text(0.567, 0.225, "\u2192", ha="center", va="center", fontsize=16, color="#4A5568")
crop_ax([0.59, 0.06, 0.12, 0.33], crops[0], "#2FBF71", "-").set_title("Re-placed on correct slice", fontsize=9.5)
bars_ax([0.79, 0.09, 0.18, 0.24], prob[0], pred[0])
fig.text(0.01, 0.93, "Safe limit (thesis):  shift \u2264 2 mm   |   box size \u00b120%   |   exact slice only\n"
         f"This box:   shift 0 mm \u2713   |   size \u00d71.0 \u2713   |   slice {offset:+d} \u2717  \u2192  STOP",
         fontsize=10, va="top", family="DejaVu Sans",
         bbox=dict(boxstyle="round,pad=0.5", fc="#EEF2F7", ec="#C9D3E0"))
fig.text(0.01, 0.06, "Bars: AI probability for each grade; dark bar = the AI's answer; \u25c0 = the radiologist's grade.",
         fontsize=8.5, color="#4A5568")
fig.text(0.425, 0.005, "Same patient, same level, same AI model. Only the slice under the box differs. "
         "Prototype: the gate is told the slice is wrong.", fontsize=8.5, color="#4A5568")
(work / "demo").mkdir(exist_ok=True)
fig_path = work / "demo" / f"gate_roi{row.roi_id}.png"
fig.savefig(fig_path, dpi=130)
print(f"\nFigure saved to {fig_path} (RSNA image: do not share).")
if not args.no_show:
    plt.show(block=not args.pause)
    if args.pause:
        plt.pause(0.5)
        input("[Enter] to close ")
