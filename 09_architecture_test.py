"""Step 9 (post hoc, added 31 Oct 2026 after step 05): is the robustness difference between
MaxViT and ConvNeXt statistically distinguishable from zero?

Not part of the frozen analysis plan; report it as an exploratory, post hoc analysis. It reads
results/predictions.csv.gz only and changes no existing file.

For each condition (and all conditions pooled) and each perturbation:
  drop_arch  = mean over that architecture's 5 seeds of (unperturbed QWK - perturbed QWK)
  diff_qwk   = drop_MaxViT - drop_ConvNeXt      (negative = MaxViT loses less = more robust)
  diff_acc   = same for accuracy loss (percentage points; negative = MaxViT more robust)
95% CIs come from the same patient-level bootstrap as step 05 (1,000 resamples of test studies,
seed 2026), with the SAME resample applied to both architectures, so the comparison is paired
by patient. A two-sided bootstrap p-value is 2 x the smaller tail share; Holm correction is
applied across all perturbations within each condition, because many comparisons are made.

Caveat (state it with the result): each condition uses a different published configuration for
each architecture, so a difference reflects architecture AND inherited hyperparameters together.

Usage:
    python 09_architecture_test.py --work ~/lss-work
Writes <work>/results/arch_comparison.csv and prints a summary.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
args = ap.parse_args()
res = Path(args.work) / "results"
pd.set_option("display.width", 200)

df = pd.read_csv(res / "predictions.csv.gz")
# Pool replicates, not seed numbers (fix, 31 Oct 2026): collapsed runs were replaced by seeds 6 and 7,
# so "seed k" did not cover the same conditions for every architecture. Replicate r is the r-th valid
# seed of each architecture x condition; per-condition results are unchanged, pooled rows now always
# combine all five conditions. The original seed is kept as train_seed.
df["train_seed"] = df["seed"]
df["seed"] = df.groupby(["arch", "condition"])["seed"].rank(method="dense").astype(int)
key = ["roi_id", "arch", "seed"]
base = df[df["factor"] == "none"][key + ["pred"]].rename(columns={"pred": "pred_base"})
df = df[df["factor"] != "none"].merge(base, on=key, how="inner")
df["pert"] = df["factor"] + "=" + df["value"].map(lambda v: f"{v:g}")
df["cell"] = df["label"] * 3 + df["pred"]
df["cell_base"] = df["label"] * 3 + df["pred_base"]
df["correct"] = (df["pred"] == df["label"]).astype(int)
df["correct_base"] = (df["pred_base"] == df["label"]).astype(int)
df_all = df.copy()
df_all["condition"] = "all"
dfx = pd.concat([df, df_all], ignore_index=True)

archs = list(C.MODEL_CONFIGS)            # ["convnext", "maxvit"]
studies = np.sort(df["study_id"].unique())
s_pos = {s: i for i, s in enumerate(studies)}
rng = np.random.default_rng(C.BOOTSTRAP_SEED)
W = rng.multinomial(len(studies), np.full(len(studies), 1 / len(studies)), size=C.N_BOOTSTRAP)
W = np.vstack([np.ones(len(studies), dtype=W.dtype), W])   # row 0 = original sample (point estimate)
WQ = np.array([[(i - j) ** 2 for j in range(3)] for i in range(3)], float).ravel() / 4


def qwk_from_counts(cm: np.ndarray) -> np.ndarray:
    m = cm.reshape(-1, 3, 3)
    n = m.sum(axis=(1, 2))
    exp = np.einsum("bi,bj->bij", m.sum(2), m.sum(1)).reshape(-1, 9) / n[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return 1 - (cm @ WQ) / (exp @ WQ)


def counts(g: pd.DataFrame, col: str) -> np.ndarray:
    t = g.groupby(["study_id", col]).size().unstack(fill_value=0).reindex(columns=range(9), fill_value=0)
    out = np.zeros((len(studies), 9))
    out[[s_pos[s] for s in t.index]] = t.values
    return out


def per_arch(g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """QWK drop and accuracy drop for every bootstrap row, averaged over this arch's seeds."""
    qd, ad = [], []
    for _, gs in g.groupby("seed"):
        cp, cb = W @ counts(gs, "cell"), W @ counts(gs, "cell_base")
        qd.append(qwk_from_counts(cb) - qwk_from_counts(cp))
        n = np.zeros(len(studies)); k = np.zeros(len(studies)); kb = np.zeros(len(studies))
        agg = gs.groupby("study_id").agg(n=("correct", "size"), k=("correct", "sum"), kb=("correct_base", "sum"))
        idx = [s_pos[s] for s in agg.index]
        n[idx], k[idx], kb[idx] = agg["n"], agg["k"], agg["kb"]
        with np.errstate(invalid="ignore", divide="ignore"):
            ad.append((W @ kb - W @ k) / (W @ n) * 100)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(qd, axis=0), np.nanmean(ad, axis=0)


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


rows = []
for (cond, pert), g in dfx.groupby(["condition", "pert"], sort=False):
    if set(g["arch"]) != set(archs):
        continue
    (q_c, a_c), (q_m, a_m) = (per_arch(g[g["arch"] == a]) for a in archs)
    dq, da = q_m - q_c, a_m - a_c                      # MaxViT minus ConvNeXt
    r = dict(condition=cond, pert=pert, factor=g["factor"].iloc[0], value=g["value"].iloc[0],
             qwk_drop_convnext=q_c[0], qwk_drop_maxvit=q_m[0], diff_qwk=dq[0],
             acc_drop_convnext_pp=a_c[0], acc_drop_maxvit_pp=a_m[0], diff_acc_pp=da[0])
    for name, d in [("qwk", dq), ("acc_pp", da)]:
        b = d[1:][~np.isnan(d[1:])]
        lo, hi = np.percentile(b, [2.5, 97.5])
        r[f"diff_{name}_ci_lo"], r[f"diff_{name}_ci_hi"] = lo, hi
        r[f"p_{name}"] = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
    rows.append(r)

out = pd.DataFrame(rows)
for cond, idx in out.groupby("condition").groups.items():
    out.loc[idx, "p_qwk_holm"] = holm(out.loc[idx, "p_qwk"].values)
    out.loc[idx, "p_acc_pp_holm"] = holm(out.loc[idx, "p_acc_pp"].values)
out["more_robust_qwk"] = np.where(out["p_qwk_holm"] < 0.05,
                                  np.where(out["diff_qwk"] < 0, "maxvit", "convnext"), "no clear difference")
out.to_csv(res / "arch_comparison.csv", index=False)

print("Architecture robustness comparison (post hoc). diff = MaxViT drop - ConvNeXt drop;"
      " negative = MaxViT more robust.\nHolm-corrected within each condition across 20 perturbations.\n")
summ = out.groupby("condition")["more_robust_qwk"].value_counts().unstack(fill_value=0)
print("Perturbations (of 20) where one architecture is more robust on QWK drop, Holm p < 0.05:")
print(summ.to_string())
show = out[out["condition"] == "all"][["pert", "qwk_drop_convnext", "qwk_drop_maxvit", "diff_qwk",
                                         "diff_qwk_ci_lo", "diff_qwk_ci_hi", "p_qwk_holm"]]
print("\nPooled over conditions:")
print(show.round(3).to_string(index=False))
print(f"\nWrote {res / 'arch_comparison.csv'}")
