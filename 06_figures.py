"""Step 6: the five planned figures (protocol Sec. 8), saved as PNG (300 dpi) and PDF.

Usage:
    python 06_figures.py --work ~/lss-work

Colours: blue = ConvNeXt, orange = MaxViT (colour-blind-safe pair, checked with a CVD
validator); the heatmap uses a diverging blue-grey-red scale centred on zero change.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
args = ap.parse_args()
res = Path(args.work) / "results"
figdir = res / "figures"
figdir.mkdir(parents=True, exist_ok=True)

INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
ARCH_COLOR = {"convnext": "#2a78d6", "maxvit": "#eb6834"}
ARCH_NAME = {"convnext": "ConvNeXt", "maxvit": "MaxViT"}
ARCH_MARK = {"convnext": "o", "maxvit": "s"}  # shape as a second cue, not colour alone
COND_NAME = {
    "spinal_canal_stenosis": "Spinal canal",
    "left_neural_foraminal_narrowing": "Left foraminal",
    "right_neural_foraminal_narrowing": "Right foraminal",
    "left_subarticular_stenosis": "Left subarticular",
    "right_subarticular_stenosis": "Right subarticular",
}
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.facecolor": "white", "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold",
})

summ = pd.read_csv(res / "metrics_summary.csv")
by_seed = pd.read_csv(res / "metrics_by_seed.csv")
archs = [a for a in C.MODEL_CONFIGS if a in set(summ["arch"])]


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}")


def pert_label(f, v):
    if f == "none":
        return "None"
    if f.startswith("shift"):
        return f"{f[6]} {v:+g} mm"
    if f == "scale":
        return f"Scale {v:g}x"
    return f"Slice {v:+g}"


# ---- Figure 1: QWK drop vs translation distance, with the safe-budget margins ----
# Same rule as safe_budget.csv: worst of the four directions at each distance, mean over seeds,
# pooled over conditions; error bars are the SD across seeds of that direction.
fig, ax = plt.subplots(figsize=(6, 4))
for arch in archs:
    s = summ[(summ["arch"] == arch) & (summ["condition"] == "all") &
             summ["factor"].isin(["shift_x_mm", "shift_y_mm"])].assign(mm=lambda x: x["value"].abs())
    worst = s.loc[s.groupby("mm")["qwk_drop_mean"].idxmax()].sort_values("mm")
    mm = np.r_[0, worst["mm"].values]
    drop = np.r_[0, worst["qwk_drop_mean"].values]
    sd = np.r_[0, worst["delta_qwk_std"].fillna(0).values]
    ax.errorbar(mm, drop, yerr=sd, color=ARCH_COLOR[arch], marker=ARCH_MARK[arch],
                ms=7, lw=2, capsize=3, label=ARCH_NAME[arch])
    ax.annotate(ARCH_NAME[arch], (mm[-1], drop[-1]), xytext=(6, 0),
                textcoords="offset points", va="center", color=INK2)
for margin, ls, name in [(C.SAFE_QWK_DROP, "--", "Primary margin"),
                         (C.SAFE_QWK_DROP_SENSITIVITY, ":", "Sensitivity margin")]:
    ax.axhline(margin, ls=ls, lw=1.2, color=MUTED)
    ax.annotate(f"{name} ({margin:.2f})", (max(C.TRANSLATION_MM), margin), xytext=(0, -3),
                textcoords="offset points", ha="right", va="top", color=INK2, fontsize=9)
ax.set_xticks([0] + C.TRANSLATION_MM)
ax.set_xlabel("ROI shift from expert coordinate (mm, worst of 4 directions)")
ax.set_ylabel("QWK drop vs unperturbed (higher = worse)")
ax.set_title("QWK drop as the ROI moves off the expert coordinate", loc="left")
ax.legend(loc="upper left", bbox_to_anchor=(0, 0.88))
fig.text(0.01, -0.07, "Pooled over conditions. Error bars: SD across 5 training seeds.", color=MUTED, fontsize=8)
save(fig, "fig1_qwk_drop_vs_shift")

# ---- Figure 2: heatmap condition x perturbation (accuracy change, pp) ------
order = [p for p in C.perturbation_grid() if p[0] != "none"]
cmap = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])
fig, axes = plt.subplots(len(archs), 1, figsize=(11, 2.4 * len(archs) + 1.2), squeeze=False, sharex=True,
                         gridspec_kw=dict(hspace=0.35))
vals = summ[summ["factor"] != "none"]["delta_acc_mean"].abs()
lim = max(0.01, float(np.nanmax(vals)) * 100) if len(vals) else 1
for ax, arch in zip(axes[:, 0], archs):
    mat = np.full((len(C.CONDITIONS), len(order)), np.nan)
    for i, cond in enumerate(C.CONDITIONS):
        for j, (f, v) in enumerate(order):
            r = summ[(summ["arch"] == arch) & (summ["condition"] == cond) & (summ["factor"] == f) & (summ["value"] == v)]
            if len(r):
                mat[i, j] = r["delta_acc_mean"].iloc[0] * 100
    im = ax.imshow(mat, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_yticks(range(len(C.CONDITIONS)), [COND_NAME[c] for c in C.CONDITIONS])
    ax.set_xticks(range(len(order)), [pert_label(f, v) for f, v in order], rotation=60, ha="right", fontsize=8)
    ax.tick_params(axis="x", labelbottom=(ax is axes[-1, 0]))
    ax.grid(False)
    ax.set_title(f"{ARCH_NAME[arch]}: change in accuracy vs unperturbed (percentage points)", loc="left")
    ax.set_xticks(np.arange(-0.5, len(order)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(C.CONDITIONS)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
fig.colorbar(im, ax=axes[:, 0], shrink=0.8, label="Accuracy change (pp); red = loss")
save(fig, "fig2_heatmap_condition_perturbation")

# ---- Figure 3: example crops chosen by a fixed rule -------------------------
show = [("none", 0.0), ("shift_x_mm", 5.0), ("shift_x_mm", 10.0), ("slice", 1.0)]
grid = C.perturbation_grid()
gi = [grid.index(p) for p in show]
preds = pd.read_csv(res / "predictions.csv.gz")
ref_arch, ref_seed = archs[0], sorted(preds["seed"].unique())[0]
p = preds[(preds["arch"] == ref_arch) & (preds["seed"] == ref_seed)]
piv = p.pivot_table(index="roi_id", columns=["factor", "value"], values="pred")
cands = piv.dropna(subset=[s for s in show if s in piv.columns])
changed = cands[(cands[show[1:]].ne(cands[show[0]], axis=0)).any(axis=1)].index.values
rng = np.random.default_rng(C.FIGURE3_ORDER_SEED)
order_ids = rng.permutation(np.sort(piv.index.values))
picked = [r for r in order_ids if r in set(changed)][:4]
if picked:
    crops = {}
    for cond in C.CONDITIONS:
        d = np.load(res / f"test_crops_{cond}.npz")
        for k, rid in enumerate(d["roi_id"]):
            if rid in picked:
                crops[rid] = d["crops"][k]
    lab = p.drop_duplicates("roi_id").set_index("roi_id")
    fig, axes = plt.subplots(len(picked), len(show), figsize=(1.9 * len(show), 2.1 * len(picked)), squeeze=False)
    for r, rid in enumerate(picked):
        for c, (f, v) in enumerate(show):
            ax = axes[r, c]
            ax.imshow(crops[rid][gi[c]], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            pr = piv.loc[rid].get((f, v), np.nan)
            ax.set_title(f"{pert_label(f, v)}\npred: {C.GRADES[int(pr)] if pr == pr else 'n/a'}", fontsize=8,
                         fontweight="normal", color=INK2)
        ax0 = axes[r, 0]
        ax0.set_ylabel(f"{COND_NAME[lab.at[rid, 'condition']]} {lab.at[rid, 'level']}\n"
                       f"label: {C.GRADES[int(lab.at[rid, 'label'])]}", fontsize=8, color=INK2)
    fig.suptitle(f"Example crops ({ARCH_NAME[ref_arch]}, seed {ref_seed}); cases picked by a fixed random "
                 f"order (seed {C.FIGURE3_ORDER_SEED}), first whose prediction changes", fontsize=8, color=MUTED)
    save(fig, "fig3_example_crops")
else:
    print("  fig3 skipped: no test case changed prediction under the shown perturbations")

# ---- Figure 4: accuracy vs ordinal error -----------------------------------
fig, ax = plt.subplots(figsize=(6, 4.5))
for arch in archs:
    s = summ[(summ["arch"] == arch) & (summ["condition"] == "all")]
    ax.scatter(s["acc_mean"], s["omae_mean"], s=40, color=ARCH_COLOR[arch], marker=ARCH_MARK[arch],
               edgecolor="white", linewidth=1, label=ARCH_NAME[arch], zorder=3)
    if arch == archs[0]:  # the unperturbed points of both models nearly coincide: label them once
        b = s[s["factor"] == "none"].iloc[0]
        ax.annotate("Unperturbed (both models)", (b["acc_mean"], b["omae_mean"]), xytext=(-36, -12),
                    textcoords="offset points", ha="right", va="center", fontsize=8, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    w = s.loc[s["acc_mean"].idxmin()]
    ax.annotate(pert_label(w["factor"], w["value"]), (w["acc_mean"], w["omae_mean"]), xytext=(6, 4),
                textcoords="offset points", fontsize=8, color=INK2)
y_lo, y_hi = ax.get_ylim()
ax.set_ylim(y_lo - 0.12 * (y_hi - y_lo), y_hi)  # room under the cluster for its label
ax.set_xlabel("Accuracy vs expert label (higher is better)")
ax.set_ylabel("Ordinal mean absolute error (lower is better)")
ax.set_title("Each point is one perturbation, pooled over conditions", loc="left")
ax.legend(loc="upper right")
fig.text(0.01, -0.04, "Mean over 5 training seeds per perturbation (21 per model).", color=MUTED, fontsize=8)
save(fig, "fig4_accuracy_vs_omae")

# ---- Figure 5: severe-error rate by perturbation type ----------------------
def ptype(f, v):
    if f == "none":
        return "None"
    if f.startswith("shift"):
        return f"Shift {abs(v):g} mm"
    return pert_label(f, v)

cats = list(dict.fromkeys(ptype(f, v) for f, v in C.perturbation_grid()))
s = by_seed[by_seed["condition"] == "all"].copy()
s["ptype"] = [ptype(f, v) for f, v in zip(s["factor"], s["value"])]
agg = s.groupby(["arch", "seed", "ptype"])["ser"].mean().reset_index() \
       .groupby(["arch", "ptype"])["ser"].agg(["mean", "std"]).reset_index()
fig, ax = plt.subplots(figsize=(9, 4))
w = 0.8 / max(1, len(archs))
x = np.arange(len(cats))
for k, arch in enumerate(archs):
    a = agg[agg["arch"] == arch].set_index("ptype").reindex(cats)
    sd = a["std"].fillna(0).values * 100
    mean = a["mean"].values * 100
    ax.bar(x + (k - (len(archs) - 1) / 2) * w, mean, w * 0.92, yerr=[np.minimum(sd, mean), sd],  # rates stay >= 0
           color=ARCH_COLOR[arch], label=ARCH_NAME[arch], capsize=2, error_kw=dict(ecolor=MUTED, lw=1))
ax.set_xticks(x, cats, rotation=40, ha="right")
ax.set_ylabel("Severe-error rate (%)\nnormal/mild <-> severe")
ax.set_title("How often a placement error produces a two-grade misgrade", loc="left")
ax.legend(loc="upper left")
ax.grid(axis="x", visible=False)
fig.text(0.01, -0.13, "Pooled over conditions; shifts averaged over the 4 directions. Error bars: SD across 5 training seeds.",
         color=MUTED, fontsize=8)
save(fig, "fig5_severe_error_rate")

print(f"Figures written to {figdir}")
