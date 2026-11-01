"""Step 14 (thesis figures, added after step 10). Extra thesis figures built from the aggregate records only (records/results/*.csv).
Same visual language as 06_figures.py: blue = ConvNeXt, orange = MaxViT, shape as second cue."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

import argparse
ap = argparse.ArgumentParser(description="Thesis figures 4.1, 4.3, 4.7, 4.8, 4.9 and 1.1, 3.1 from the step 5/9 result tables")
ap.add_argument("--results", default="records/results", help="folder with metrics_summary.csv, metrics_by_seed.csv, metrics_by_level.csv, arch_comparison.csv")
ap.add_argument("--out", default="figs_thesis")
args = ap.parse_args()
R = Path(args.results)
OUT = Path(args.out); OUT.mkdir(exist_ok=True)
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
AC = {"convnext": "#2a78d6", "maxvit": "#eb6834"}
AN = {"convnext": "ConvNeXt", "maxvit": "MaxViT"}
AM = {"convnext": "o", "maxvit": "s"}
CONDS = ["spinal_canal_stenosis", "left_neural_foraminal_narrowing", "right_neural_foraminal_narrowing",
         "left_subarticular_stenosis", "right_subarticular_stenosis"]
CN = dict(zip(CONDS, ["Spinal canal", "Left foraminal", "Right foraminal", "Left subarticular",
                      "Right subarticular"]))
LEVELS = ["L1/L2", "L2/L3", "L3/L4", "L4/L5", "L5/S1"]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": BASE, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.facecolor": "white", "axes.titlecolor": INK,
    "axes.titlesize": 10.5, "axes.titleweight": "bold"})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(name)


summ = pd.read_csv(R / "metrics_summary.csv")
seed = pd.read_csv(R / "metrics_by_seed.csv")
lev = pd.read_csv(R / "metrics_by_level.csv")
arch = pd.read_csv(R / "arch_comparison.csv")

# ---- T1: per-condition worst-direction QWK drop vs shift distance ----
fig, axes = plt.subplots(1, 5, figsize=(13, 3.2), sharey=True)
for ax, c in zip(axes, CONDS):
    for a in AC:
        ys, es = [0.0], [0.0]
        for d in (2, 5, 10):
            g = summ[(summ.arch == a) & (summ.condition == c) & summ.factor.str.startswith("shift")
                     & (summ.value.abs() == d)]
            w = g.loc[g.qwk_drop_mean.idxmax()]
            ys.append(w.qwk_drop_mean)
            sd = seed[(seed.arch == a) & (seed.condition == c) & (seed.factor == w.factor) & (seed.value == w.value)]
            es.append(sd["delta_qwk"].std() if "delta_qwk" in sd else 0)
        ax.errorbar([0, 2, 5, 10], ys, yerr=es, color=AC[a], marker=AM[a], ms=5, lw=2, capsize=2, label=AN[a])
    ax.axhline(0.10, ls="--", lw=1, color=MUTED)
    ax.axhline(0.05, ls=":", lw=1, color=MUTED)
    ax.set_title(CN[c]); ax.set_xticks([0, 2, 5, 10]); ax.set_xlabel("Shift (mm)")
axes[0].set_ylabel("QWK drop (worst of 4 directions)")
axes[0].legend(loc="upper left")
fig.text(0.01, -0.08, "Mean over 5 seeds; error bars SD across seeds. Dashed: 0.10 margin; dotted: 0.05.",
         color=MUTED, fontsize=8.5)
save(fig, "t1_qwk_drop_by_condition")

# ---- T2: unperturbed accuracy and QWK by level x condition (heatmaps) ----
base = lev[lev.pert == "none=0"]
fig, axes = plt.subplots(2, 2, figsize=(11, 6.2))
for j, a in enumerate(AC):
    for i, (m, cmap, lo, hi, lab) in enumerate([("acc", "Blues", 0.6, 1.0, "Accuracy"),
                                                ("qwk", "Blues", 0.3, 0.9, "QWK")]):
        ax = axes[i, j]
        M = base[base.arch == a].pivot(index="condition", columns="level", values=m).loc[CONDS, LEVELS]
        im = ax.imshow(M.values, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")
        for r in range(5):
            for k in range(5):
                v = M.values[r, k]
                ax.text(k, r, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if (v - lo) / (hi - lo) > 0.6 else INK)
        ax.set_xticks(range(5), LEVELS); ax.set_yticks(range(5), [CN[c] for c in CONDS]); ax.grid(False)
        ax.set_title(f"{AN[a]}: {lab}")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
fig.tight_layout()
save(fig, "t2_baseline_by_level")

# ---- T3: accuracy change by level, key perturbations, pooled over conditions (n-weighted) ----
lev["dn"] = lev.delta_acc * lev.n
panels = [("5 mm shift (mean of 4)", lambda d: d.factor.str.startswith("shift") & (d.value.abs() == 5)),
          ("10 mm shift (mean of 4)", lambda d: d.factor.str.startswith("shift") & (d.value.abs() == 10)),
          ("Slice ±1", lambda d: (d.factor == "slice") & (d.value.abs() == 1)),
          ("Slice ±2", lambda d: (d.factor == "slice") & (d.value.abs() == 2))]
fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), sharey=True)
for ax, (t, f) in zip(axes, panels):
    g = lev[f(lev)]
    for a in AC:
        h = g[g.arch == a].groupby("level").apply(lambda x: x.dn.sum() / x.n.sum() * 100).reindex(LEVELS)
        ax.plot(LEVELS, h.values, color=AC[a], marker=AM[a], lw=2, ms=6, label=AN[a])
    ax.set_title(t); ax.tick_params(axis="x", rotation=0)
axes[0].set_ylabel("Accuracy change (pp)")
axes[0].legend(loc="lower left")
fig.text(0.01, -0.06, "Pooled over the five conditions, weighted by ROIs per level; mean over 5 seeds.",
         color=MUTED, fontsize=8.5)
save(fig, "t3_level_sensitivity")

# ---- T4: architecture difference in QWK drop, pooled, with 95% CI ----
g = arch[arch.condition == "all"].copy()
order = ["shift_x_mm=-2", "shift_x_mm=2", "shift_y_mm=-2", "shift_y_mm=2", "shift_x_mm=-5", "shift_x_mm=5",
         "shift_y_mm=-5", "shift_y_mm=5", "shift_x_mm=-10", "shift_x_mm=10", "shift_y_mm=-10", "shift_y_mm=10",
         "scale=0.8", "scale=0.9", "scale=1.1", "scale=1.2", "slice=-2", "slice=-1", "slice=1", "slice=2"]
g = g.set_index("pert").loc[order].reset_index()


def lab(p):
    f, v = p.split("="); v = float(v)
    if f.startswith("shift"):
        return f"{f[6]} {v:+g} mm"
    return f"Scale {v:g}x" if f == "scale" else f"Slice {v:+g}"


fig, ax = plt.subplots(figsize=(6.5, 6.4))
y = np.arange(len(g))[::-1]
sig = g.p_qwk_holm < 0.05
ax.errorbar(g.diff_qwk, y, xerr=[g.diff_qwk - g.diff_qwk_ci_lo, g.diff_qwk_ci_hi - g.diff_qwk], fmt="none",
            ecolor=MUTED, lw=1.4, capsize=2)
ax.scatter(g.diff_qwk[sig], y[sig], color=INK, marker="D", s=30, zorder=3, label="Holm p < 0.05")
ax.scatter(g.diff_qwk[~sig], y[~sig], facecolor="white", edgecolor=INK, marker="D", s=30, zorder=3,
           label="Not significant")
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(y, [lab(p) for p in g.pert]); ax.grid(axis="y", visible=False)
ax.set_xlabel("MaxViT minus ConvNeXt QWK drop\n(negative = MaxViT loses less agreement)")
ax.legend(loc="lower left")
save(fig, "t4_arch_difference")

# ---- T5: stability and adjacent-grade drift, pooled ----
p = summ[(summ.condition == "all") & (summ.factor != "none")].copy()
p["lab"] = p.pert.map(lab)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
labs = [lab(x) for x in order]
yy = np.arange(len(order))[::-1]
for ax, (m, t) in zip(axes, [("stability_mean", "Stability (prediction unchanged)"),
                              ("drift1_mean", "Adjacent-grade drift (one-grade move)")]):
    for k, a in enumerate(AC):
        v = p[p.arch == a].set_index("pert").loc[order, m]
        ax.scatter(v.values * 100, yy + (0.15 if k == 0 else -0.15), color=AC[a], marker=AM[a], s=34, label=AN[a])
    ax.set_title(t); ax.set_xlabel("% of ROIs")
axes[0].set_yticks(yy, labs); axes[0].legend(loc="lower left")
for ax in axes:
    ax.grid(axis="y", visible=False)
save(fig, "t5_stability_drift")

# ---- T6: two-stage pipeline schematic ----
fig, ax = plt.subplots(figsize=(11, 2.4)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 2.5)


def box(x, y, w, h, title, sub, fc="#f4f3ef", ec=BASE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=10.5, weight="bold", color=INK)
    ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=8.6, color=INK2)


def arrow(x0, x1, y, txt=""):
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.4))
    if txt:
        ax.text((x0 + x1) / 2, y + 0.22, txt, ha="center", fontsize=8.3, color=INK2)


box(0.1, 1.1, 2.0, 1.2, "MRI study", "sagittal T1, T2/STIR,\naxial T2")
box(2.9, 1.1, 2.3, 1.2, "Stage 1: localiser", "picks slice and point\n(x, y, instance)")
box(6.0, 1.1, 2.0, 1.2, "ROI crop", "12.5% of image,\nresized to 64 × 64")
box(8.8, 1.1, 2.1, 1.2, "Stage 2: grader", "normal/mild, moderate,\nsevere")
arrow(2.1, 2.9, 1.7); arrow(5.2, 6.0, 1.7, "placement\nerror enters"); arrow(8.0, 8.8, 1.7)
ax.text(2.9, 0.45, "Research setting: expert places the point (no error)\nClinical setting: algorithm places it (slice and in-plane error)",
        ha="left", va="center", fontsize=8.4, color=INK2)
ax.text(9.85, 0.45, "This study: perturb the crop\n(shift, scale, slice) and re-grade", ha="center", va="center",
        fontsize=8.4, color="#b4451f")
save(fig, "t6_pipeline")

# ---- T7: study workflow ----
fig, ax = plt.subplots(figsize=(12, 2.4)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0.5, 2.6)
steps = [("1 Index", "link grades,\ncoordinates"), ("2 Crops", "expert-centred\n64 × 64 ROIs"),
         ("3 Train", "2 archs × 5 cond.\n× 5 seeds"), ("Freeze", "plan tagged in git\nbefore test use"),
         ("4 Perturb", "21 conditions\nper test ROI"), ("5 Analyse", "endpoints,\nbootstrap, budget"),
         ("6–10 Report", "figures, checks,\nCIs, arch. test")]
w = 1.36
for i, (t, s) in enumerate(steps):
    x = 0.1 + i * 1.55
    fc = "#fdeee7" if t == "Freeze" else "#f4f3ef"
    box(x, 1.2, w, 1.25, t, s, fc=fc)
    if i < len(steps) - 1:
        arrow(x + w, x + 1.55, 1.82)
ax.text(2.4, 0.75, "training and validation data only", ha="center", fontsize=8.6, color=INK2)
ax.text(8.0, 0.75, "held-out test set (296 studies, 7,310 ROIs)", ha="center", fontsize=8.6, color=INK2)
save(fig, "t7_workflow")
