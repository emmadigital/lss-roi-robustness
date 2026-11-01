"""Step 15: explanatory diagrams (Figures 3.2, 3.3, 5.1, 6.1); no data needed.

Usage: OUTDIR=figs_thesis python 15_diagrams.py

Explanatory diagrams for the thesis and defence deck (own designs, no third-party images)."""
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Circle

OUT = Path(os.environ.get("OUTDIR", "figs_thesis")); OUT.mkdir(exist_ok=True)
INK, INK2, MUTED, LINE = "#14213d", "#4a5568", "#8a8f98", "#c9ced6"
BLUE, ORANGE, GREEN, RED, AMBER = "#2a78d6", "#eb6834", "#2f9e6e", "#d64545", "#e0a526"
PALE = {"blue": "#e8f1fb", "orange": "#fdeee7", "green": "#e6f4ed", "red": "#fbe9e9", "amber": "#fbf3df", "grey": "#f3f4f6"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def box(ax, x, y, w, h, fc, ec=LINE, lw=1.2, r=0.12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.02,rounding_size={r}", fc=fc, ec=ec, lw=lw))


import os
NOTITLE = os.environ.get("NOTITLE") == "1"


def txt(ax, x, y, s, size=10, w="normal", c=INK, ha="center", va="center", **k):
    if NOTITLE and size >= 14 and ha == "left":
        return
    ax.text(x, y, s, fontsize=size, fontweight=w, color=c, ha=ha, va=va, **k)


def arrow(ax, x0, y0, x1, y1, c=INK2, lw=1.6, style="-|>", ms=14, **k):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, color=c, lw=lw, **k))


def badge(ax, x, y, n, c=INK):
    ax.add_patch(Circle((x, y), 0.22, fc=c, ec="white", lw=1.5, zorder=5))
    txt(ax, x, y, str(n), 10, "bold", "white", zorder=6)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(name)


# ------------------------------------------------------------------ D1 clinical workflow
fig, ax = plt.subplots(figsize=(15, 5.6)); ax.set_xlim(0, 15); ax.set_ylim(0, 5.6); ax.axis("off")
txt(ax, 0.2, 5.35, "Proposed use: where the error budget sits in a clinical AI pipeline", 15, "bold", ha="left")
steps = [(0.2, "MRI study", "sagittal T1, T2/STIR\naxial T2", PALE["grey"]),
         (2.75, "Localiser", "chooses slice and\npoint for each level", PALE["blue"]),
         (5.3, "Budget check", "", PALE["amber"]),
         (8.55, "Grader", "normal/mild,\nmoderate, severe", PALE["blue"]),
         (11.1, "Radiologist", "reviews flagged\nlevels and signs", PALE["green"])]
ys, hh = 3.15, 1.75
for i, (x, t, s, fc) in enumerate(steps):
    w = 3.0 if t == "Budget check" else 2.2
    box(ax, x, ys, w, hh, fc, ec=AMBER if t == "Budget check" else LINE, lw=2 if t == "Budget check" else 1.2)
    txt(ax, x + w / 2, ys + hh - 0.35, t, 12, "bold")
    if s:
        txt(ax, x + w / 2, ys + 0.65, s, 9.5, c=INK2)
    nxt = steps[i + 1][0] if i + 1 < len(steps) else None
    if nxt is not None:
        arrow(ax, x + w + 0.03, ys + hh / 2, nxt - 0.03, ys + hh / 2)
# budget rules inside the check box
rules = [("In-plane error", "≤ 2 mm", GREEN), ("Box size", "± 20%", GREEN), ("Slice", "exact only", RED)]
for k, (a, b, c) in enumerate(rules):
    yy = ys + hh - 0.78 - k * 0.36
    ax.add_patch(Circle((5.55, yy), 0.08, fc=c, ec="none"))
    txt(ax, 5.75, yy, a, 9.5, ha="left", c=INK2)
    txt(ax, 8.15, yy, b, 9.5, "bold", ha="right")
# fail path
arrow(ax, 6.8, ys - 0.02, 6.8, 2.05, c=RED)
box(ax, 5.3, 0.9, 3.0, 1.1, PALE["red"], ec=RED)
txt(ax, 6.8, 1.62, "Outside budget", 10.5, "bold", c=RED)
txt(ax, 6.8, 1.2, "re-localise, or send the level\nto manual reading", 9, c=INK2)
txt(ax, 7.0, 2.55, "fails", 9, c=RED, ha="left")
txt(ax, 8.42, 4.25, "passes", 9, c=GREEN, ha="left")
# radiologist attention notes
box(ax, 13.45, 3.15, 1.45, 1.75, "white", ec=LINE)
txt(ax, 14.17, 4.6, "Watch for", 9.5, "bold")
txt(ax, 14.17, 3.85, "false severe\ncalls (most\nfailures)\n\nmissed severe:\nsubarticular ±2\nslices; canal\n±10 mm", 7.6, c=INK2)
arrow(ax, 13.32, 4.0, 13.43, 4.0, c=MUTED, ms=8)
# evidence strip
box(ax, 0.2, 0.25, 4.6, 2.3, PALE["grey"])
txt(ax, 0.4, 2.25, "Why the check matters", 10.5, "bold", ha="left")
txt(ax, 0.4, 1.35, "• Best published slice selector: 71% exact\n  → about 29% of spinal canal crops\n     fall outside the budget\n• One wrong slice costs at least as much\n  QWK as a 5 mm shift (0.23–0.26)", 9, c=INK2, ha="left")
box(ax, 8.9, 0.25, 6.0, 2.3, PALE["grey"])
txt(ax, 9.1, 2.25, "What each user does with it", 10.5, "bold", ha="left")
txt(ax, 9.1, 1.3, "Vendors: test localisers in mm and exact-slice rate\nHospitals: ask for placement tolerance, not only accuracy\nRadiologists: treat severe calls as prompts to review\nResearchers: report robustness across training seeds", 9, c=INK2, ha="left")
save(fig, "d1_clinical_workflow")

# ------------------------------------------------------------------ D2 perturbation design infographic
fig, ax = plt.subplots(figsize=(15, 6.6)); ax.set_xlim(0, 15); ax.set_ylim(0, 6.6); ax.axis("off")
txt(ax, 0.2, 6.35, "Study design: perturb the expert ROI, re-grade with frozen models, measure the loss", 14, "bold", ha="left")
cols = [(0.2, "Expert ROI", PALE["blue"]), (3.95, "Placement errors", PALE["orange"]),
        (8.2, "Endpoints", PALE["green"]), (11.75, "Safe error budget", PALE["amber"])]
widths = [3.45, 3.95, 3.25, 3.05]
for k, ((x, t, fc), w) in enumerate(zip(cols, widths)):
    box(ax, x, 0.3, w, 5.6, fc)
    badge(ax, x + 0.35, 5.55, k + 1, [BLUE, ORANGE, GREEN, AMBER][k])
    txt(ax, x + 0.7, 5.55, t, 11.5, "bold", ha="left")
    if k < 3:
        arrow(ax, x + w + 0.02, 3.1, cols[k + 1][0] - 0.02, 3.1, c=INK2, lw=2)
# panel 1: slice with crop
from synth_crop import synth_spine
sp_img, sp_discs, canal_x = synth_spine()
by = sp_discs["L4/L5"]; bx = canal_x(by)              # expert point at L4/L5, in image pixels
r0 = int(by - 300)                                    # 460 x 460 view, L2 to S1
ax.imshow(sp_img[r0:r0 + 460, :], cmap="gray", vmin=0, vmax=1, extent=(0.6, 3.2, 2.2, 4.8), zorder=2, aspect="auto")
X = lambda c: 0.6 + c / 460 * 2.6
Y = lambda r: 4.8 - (r - r0) / 460 * 2.6
bw = 64 / 460 * 2.6
ax.add_patch(Rectangle((X(bx) - bw / 2, Y(by) - bw / 2), bw, bw, fc="none", ec="#ffd166", lw=2, zorder=3))
ax.plot([X(bx)], [Y(by)], "o", color="#ffd166", ms=4, zorder=3)
ax.text(0.68, 4.68, "MRI slice (schematic)", fontsize=8, color="white", va="top", zorder=4,
        bbox=dict(fc="#14213d", ec="none", pad=2, alpha=0.85))
ax.text(X(bx) + bw / 2 + 0.06, Y(by), "box\n12.5%", fontsize=7.5, color="#ffd166", va="center", zorder=4,
        bbox=dict(fc="#14213d", ec="none", pad=1.5, alpha=0.85))
txt(ax, 1.9, 1.65, "expert point (x, y, slice)\n→ 64 × 64 crop\n→ ConvNeXt / MaxViT", 9, c=INK2)
txt(ax, 1.9, 0.7, "50 models, weights frozen", 8.5, "bold", c=BLUE)
# panel 2: three perturbation types
ZR = 100                                              # zoom: 200 x 200 pixels around the expert point
zoom = sp_img[int(by - ZR):int(by + ZR), int(bx - ZR):int(bx + ZR)]
zoom_next = gaussian_filter(np.roll(zoom, 9, axis=1), 2.5) * 0.85   # stand-in for the neighbouring slice


def mini(x, y, dx=0, dy=0, s=1.0, lab="", ghost=True, im=None):
    ax.imshow(zoom if im is None else im, cmap="gray", vmin=0, vmax=1, extent=(x, x + 0.9, y, y + 0.9), zorder=2, aspect="auto")
    if ghost:
        ax.add_patch(Rectangle((x + 0.3, y + 0.3), 0.3, 0.3, fc="none", ec="#e6e8eb", lw=1.2, ls="--", zorder=3))
    w = 0.3 * s
    ax.add_patch(Rectangle((x + 0.45 - w / 2 + dx, y + 0.45 - w / 2 + dy), w, w, fc="none", ec="#ff9f68", lw=1.8, zorder=3))
items = [("Shift", "±2, ±5, ±10 mm\nalong x and y", dict(dx=0.18, dy=0.1)),
         ("Scale", "0.8×, 0.9×,\n1.1×, 1.2×", dict(s=1.6)),
         ("Slice offset", "±1, ±2 slices\n(≈ 4.5 mm each)", dict())]
for i, (t, s, kw) in enumerate(items):
    y = 4.15 - i * 1.45
    if t == "Slice offset":
        for j, off in enumerate([0.12, 0.06]):
            ax.add_patch(Rectangle((4.25 + off, y + off), 0.9, 0.9, fc=["#55595f", "#3f434a"][j], ec="white", lw=0.6, zorder=2))
        mini(4.25, y, ghost=False, im=zoom_next)
        ax.add_patch(Rectangle((4.25, y), 0.9, 0.9, fc="none", ec="white", lw=0.6, zorder=3))
    else:
        mini(4.25, y, **kw)
    txt(ax, 5.4, y + 0.62, t, 10.5, "bold", ha="left")
    txt(ax, 5.4, y + 0.22, s, 8.8, c=INK2, ha="left")
txt(ax, 5.92, 0.55, "20 errors + unperturbed = 21 per ROI\n7,310 test ROIs · one factor at a time", 8.5, "bold", c=ORANGE)
# panel 3: endpoints
eps = [("Accuracy (primary)", "exact grade agreement"), ("QWK", "chance-corrected, ordinal"),
       ("O-MAE · SER", "grade distance · 2-grade errors"), ("Stability · drift", "vs the model's own prediction"),
       ("By condition and level", "5 conditions × L1/L2–L5/S1"), ("Patient bootstrap", "1,000 resamples → 95% CI")]
for i, (a, b) in enumerate(eps):
    y = 4.85 - i * 0.72
    ax.add_patch(Circle((8.55, y), 0.07, fc=GREEN, ec="none"))
    txt(ax, 8.72, y + 0.1, a, 9.5, "bold", ha="left")
    txt(ax, 8.72, y - 0.18, b, 8.3, c=INK2, ha="left")
# panel 4: budget rule
txt(ax, 13.27, 4.75, "QWK drop ≤ 0.10", 13, "bold")
txt(ax, 13.27, 4.35, "(sensitivity: ≤ 0.05)", 9, c=INK2)
txt(ax, 13.27, 3.75, "worst of 4 directions,\nlargest safe distance", 9, c=INK2)
res = [("In-plane", "≈ 2 mm", GREEN), ("Scale", "± 20% safe", GREEN), ("Slice", "0 — exact only", RED)]
for i, (a, b, c) in enumerate(res):
    y = 2.75 - i * 0.62
    box(ax, 12.0, y - 0.24, 2.55, 0.48, "white", ec=c, lw=1.5, r=0.08)
    txt(ax, 12.15, y, a, 9.5, ha="left", c=INK2)
    txt(ax, 14.45, y, b, 9.5, "bold", ha="right", c=c)
txt(ax, 13.27, 0.65, "plan frozen in git before testing", 8.5, "bold", c=AMBER)
save(fig, "d2_study_design")

# ------------------------------------------------------------------ D3 error budget card
fig, ax = plt.subplots(figsize=(12, 4.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")
txt(ax, 0.2, 4.35, "The error budget a localiser must meet", 14, "bold", ha="left")
cards = [("In-plane shift", "≈ 2 mm", "6–8% of the crop width", "2 mm: −1.3 to −3.2 accuracy points,\nQWK drop ≤ 0.05\n5 mm: QWK drop 0.15–0.26", GREEN, PALE["green"]),
         ("Box size", "± 20%", "about ± 5–7 mm", "largest QWK drop 0.04;\naccuracy change −1.8 to +0.5\npoints", GREEN, PALE["green"]),
         ("Slice choice", "exact slice", "one slice ≈ 4.5 mm", "±1 slice: QWK drop 0.23–0.26\n(every condition fails)\n±2 slices: 0.59–0.67", RED, PALE["red"])]
for i, (t, big, sub, ev, c, fc) in enumerate(cards):
    x = 0.2 + i * 3.95
    box(ax, x, 0.25, 3.7, 3.75, fc, ec=c, lw=2)
    txt(ax, x + 1.85, 3.6, t, 12, "bold", c=INK2)
    txt(ax, x + 1.85, 2.85, big, 24, "bold", c=c)
    txt(ax, x + 1.85, 2.25, sub, 9.5, c=INK2)
    ax.plot([x + 0.3, x + 3.4], [1.95, 1.95], color=c, lw=0.8, alpha=0.5)
    txt(ax, x + 1.85, 1.1, ev, 9, c=INK2)
save(fig, "d3_error_budget")

# ------------------------------------------------------------------ D4 architectures
fig, ax = plt.subplots(figsize=(15, 6.2)); ax.set_xlim(0, 15); ax.set_ylim(0, 6.2); ax.axis("off")
txt(ax, 0.2, 5.95, "The two graders: same input and head, different backbone", 14, "bold", ha="left")
# input
from synth_crop import synth_crop
ax.imshow(synth_crop(), cmap="gray", vmin=0, vmax=1, extent=(0.3, 1.6, 2.45, 3.75), interpolation="bilinear", zorder=3, aspect="auto"); ax.set_xlim(0, 15); ax.set_ylim(0, 6.2)
txt(ax, 0.95, 3.95, "64 × 64 crop", 9, "bold")
txt(ax, 0.95, 2.0, "schematic sagittal T2\nat a disc level\ngrey → 3 channels,\nImageNet normalised", 7.5, c=INK2)
arrow(ax, 1.65, 4.3, 2.35, 4.6); arrow(ax, 1.65, 1.9, 2.35, 1.55)
# ConvNeXt lane
box(ax, 2.4, 3.55, 8.2, 2.05, PALE["blue"], ec=BLUE, lw=1.6)
txt(ax, 2.6, 5.3, "ConvNeXt-Small  (convolutional)", 11, "bold", c=BLUE, ha="left")
cn = ["Patch stem\n4×4, stride 4", "7×7 depthwise\nconvolution", "LayerNorm", "1×1 conv ×4\n+ GELU", "1×1 conv ÷4\n+ residual"]
for i, s in enumerate(cn):
    x = 2.6 + i * 1.6
    box(ax, x, 3.95, 1.4, 1.1, "white", ec=BLUE, r=0.08)
    txt(ax, x + 0.7, 4.5, s, 8.3)
    if i < 4:
        arrow(ax, x + 1.42, 4.5, x + 1.58, 4.5, ms=9)
txt(ax, 6.6, 3.73, "block repeated in 4 stages (3, 3, 27, 3) · features 768", 8, c=INK2)
# MaxViT lane
box(ax, 2.4, 0.5, 8.2, 2.05, PALE["orange"], ec=ORANGE, lw=1.6)
txt(ax, 2.6, 2.25, "MaxViT-Tiny / Small  (convolution + attention)", 11, "bold", c=ORANGE, ha="left")
mv = ["Conv stem", "MBConv\n(depthwise conv\n+ SE)", "Block attention\nlocal windows", "Grid attention\nsparse, global", "MLP\n+ residual"]
for i, s in enumerate(mv):
    x = 2.6 + i * 1.6
    box(ax, x, 0.9, 1.4, 1.1, "white", ec=ORANGE, r=0.08)
    txt(ax, x + 0.7, 1.45, s, 8.3)
    if i < 4:
        arrow(ax, x + 1.42, 1.45, x + 1.58, 1.45, ms=9)
txt(ax, 6.6, 0.68, "block repeated in 4 stages · local and global interaction at linear cost", 8, c=INK2)
# head
arrow(ax, 10.65, 4.55, 11.35, 3.4); arrow(ax, 10.65, 1.55, 11.35, 2.75)
box(ax, 11.4, 2.3, 1.6, 1.6, PALE["grey"])
txt(ax, 12.2, 3.1, "Global pool\n→ MLP head\n(1–3 hidden,\ndropout)", 8.8)
arrow(ax, 13.05, 3.1, 13.4, 3.1)
for i, (g, c) in enumerate([("Normal/mild", "#cfe8d6"), ("Moderate", "#f6dfa6"), ("Severe", "#f2b3b3")]):
    box(ax, 13.45, 3.75 - i * 0.62, 1.4, 0.48, c, ec="none", r=0.06)
    txt(ax, 14.15, 3.99 - i * 0.62, g, 8.8)
txt(ax, 12.2, 1.75, "ImageNet-pretrained,\nall layers fine-tuned;\nconfigs from Trînc et al.", 8, c=INK2)
save(fig, "d4_architectures")
