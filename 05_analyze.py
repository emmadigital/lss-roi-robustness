"""Step 5: compute the protocol endpoints from the perturbed predictions.

Usage:
    python 05_analyze.py --work ~/lss-work

Writes to <work>/results/:
  metrics_by_seed.csv    every endpoint per architecture x seed x condition x perturbation
  metrics_summary.csv    mean and SD across seeds, plus patient-level bootstrap 95% CIs for
                         the primary endpoint (accuracy lost) and the severe-error-rate change
  metrics_by_level.csv   the same endpoints stratified by spinal level (mean across seeds)
  safe_budget.csv        per architecture x condition x margin: largest safe shift (mm) and the
                         scale / slice levels outside the margin (config.SAFE_QWK_DROP, _SENSITIVITY)
  safe_budget_detail.csv every perturbation's QWK drop with its bootstrap 95% CI and pass/fail

Endpoints (protocol Sec. 6). Every perturbed prediction is paired with the SAME model's
unperturbed prediction on the SAME ROI, so slice offsets that run off the series are
dropped from both sides.
  acc            exact agreement with the expert label
  delta_acc      acc(perturbed) - acc(unperturbed)          <- primary endpoint
  qwk / delta_qwk  quadratic weighted kappa vs the expert label; qwk_drop = -delta_qwk
  ser            severe-error rate: |label - pred| == 2 (normal/mild <-> severe)
  omae           ordinal mean absolute error
  stability      perturbed pred == unperturbed pred (stability, not accuracy)
  drift1         perturbed pred moves exactly one grade from the unperturbed pred
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
args = ap.parse_args()
res = Path(args.work) / "results"

df = pd.read_csv(res / "predictions.csv.gz")
# Pool replicates, not seed numbers (fix, 31 Oct 2026): collapsed runs were replaced by seeds 6 and 7,
# so "seed k" did not cover the same conditions for every architecture. Replicate r is the r-th valid
# seed of each architecture x condition; per-condition results are unchanged, pooled rows now always
# combine all five conditions. The original seed is kept as train_seed.
df["train_seed"] = df["seed"]
df["seed"] = df.groupby(["arch", "condition"])["seed"].rank(method="dense").astype(int)
key = ["roi_id", "arch", "seed"]
base = df[df["factor"] == "none"][key + ["pred"]].rename(columns={"pred": "pred_base"})
df = df.merge(base, on=key, how="inner")
df["pert"] = df["factor"] + "=" + df["value"].map(lambda v: f"{v:g}")
df["correct"] = (df["pred"] == df["label"]).astype(int)
df["correct_base"] = (df["pred_base"] == df["label"]).astype(int)
df["severe_err"] = ((df["pred"] - df["label"]).abs() == 2).astype(int)
df["severe_err_base"] = ((df["pred_base"] - df["label"]).abs() == 2).astype(int)

# Pooled "all conditions" rows alongside each condition
df_all = df.copy()
df_all["condition"] = "all"
dfx = pd.concat([df, df_all], ignore_index=True)


def qwk(y, p) -> float:
    if len(np.unique(np.concatenate([y, p]))) < 2:
        return np.nan
    return cohen_kappa_score(y, p, weights="quadratic", labels=[0, 1, 2])


def endpoint_row(g: pd.DataFrame) -> pd.Series:
    y, p, pb = g["label"].values, g["pred"].values, g["pred_base"].values
    return pd.Series(dict(
        n=len(g),
        acc=g["correct"].mean(), acc_base=g["correct_base"].mean(),
        delta_acc=g["correct"].mean() - g["correct_base"].mean(),
        qwk=qwk(y, p), qwk_base=qwk(y, pb),
        ser=g["severe_err"].mean(), delta_ser=g["severe_err"].mean() - g["severe_err_base"].mean(),
        omae=np.abs(y - p).mean(),
        stability=(p == pb).mean(), drift1=(np.abs(p - pb) == 1).mean()))


grp = ["arch", "seed", "condition", "factor", "value", "pert"]
by_seed = dfx.groupby(grp, sort=False).apply(endpoint_row, include_groups=False).reset_index()
by_seed["delta_qwk"] = by_seed["qwk"] - by_seed["qwk_base"]
by_seed.to_csv(res / "metrics_by_seed.csv", index=False)

# Mean and SD across seeds
metrics = ["acc", "delta_acc", "qwk", "delta_qwk", "ser", "delta_ser", "omae", "stability", "drift1"]
g2 = ["arch", "condition", "factor", "value", "pert"]
summ = by_seed.groupby(g2, sort=False)[metrics].agg(["mean", "std"])
summ.columns = [f"{m}_{s}" for m, s in summ.columns]
summ = summ.reset_index()
summ["n_seeds"] = by_seed.groupby(g2, sort=False).size().values

# Patient-level (study) bootstrap, averaged over seeds: delta_acc, delta_ser and the QWK drop.
# QWK is not a mean of per-ROI values, so each resample re-weights per-study confusion counts.
rng = np.random.default_rng(C.BOOTSTRAP_SEED)
dfx["d_acc"] = dfx["correct"] - dfx["correct_base"]
dfx["d_ser"] = dfx["severe_err"] - dfx["severe_err_base"]
dfx["cell"] = dfx["label"] * 3 + dfx["pred"]
dfx["cell_base"] = dfx["label"] * 3 + dfx["pred_base"]
studies = np.sort(df["study_id"].unique())
s_pos = {s: i for i, s in enumerate(studies)}
W = rng.multinomial(len(studies), np.full(len(studies), 1 / len(studies)), size=C.N_BOOTSTRAP)  # (B, S)
WQ = np.array([[(i - j) ** 2 for j in range(3)] for i in range(3)], float).ravel() / 4


def qwk_from_counts(cm: np.ndarray) -> np.ndarray:
    """Quadratic weighted kappa for a batch of flattened 3x3 confusion matrices, shape (B, 9)."""
    m = cm.reshape(-1, 3, 3)
    n = m.sum(axis=(1, 2))
    exp = np.einsum("bi,bj->bij", m.sum(2), m.sum(1)).reshape(-1, 9) / n[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return 1 - (cm @ WQ) / (exp @ WQ)


def study_counts(gs: pd.DataFrame, col: str) -> pd.DataFrame:
    return gs.groupby(["study_id", col]).size().unstack(fill_value=0).reindex(columns=range(9), fill_value=0)


ci_rows = []
for keys, g in dfx.groupby(g2, sort=False):
    per_seed = []
    for _, gs in g.groupby("seed"):
        agg = gs.groupby("study_id")[["d_acc", "d_ser"]].sum()
        cnt = gs.groupby("study_id").size()
        cols = np.array([s_pos[s] for s in agg.index])
        Ws = W[:, cols]
        cp = Ws @ study_counts(gs, "cell").reindex(agg.index).values
        cb = Ws @ study_counts(gs, "cell_base").reindex(agg.index).values
        den = Ws @ cnt.values
        with np.errstate(invalid="ignore", divide="ignore"):
            per_seed.append(np.stack([Ws @ agg["d_acc"].values / den, Ws @ agg["d_ser"].values / den,
                                      qwk_from_counts(cb) - qwk_from_counts(cp)]))
    with warnings.catch_warnings():  # a resample with a single grade gives NaN QWK; ignored
        warnings.simplefilter("ignore", RuntimeWarning)
        boot = np.nanmean(np.stack(per_seed), axis=0)  # (3, B), mean over seeds
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=1)
    ci_rows.append(dict(zip(g2, keys)) | dict(delta_acc_ci_lo=lo[0], delta_acc_ci_hi=hi[0],
                                              delta_ser_ci_lo=lo[1], delta_ser_ci_hi=hi[1],
                                              qwk_drop_ci_lo=lo[2], qwk_drop_ci_hi=hi[2]))
summ = summ.merge(pd.DataFrame(ci_rows), on=g2, how="left")
summ["qwk_drop_mean"] = -summ["delta_qwk_mean"]
summ.to_csv(res / "metrics_summary.csv", index=False)

# Stratified by spinal level (mean across seeds)
lev = df.groupby(["arch", "seed", "condition", "level", "factor", "value", "pert"], sort=False) \
        .apply(endpoint_row, include_groups=False).reset_index()
lev = lev.groupby(["arch", "condition", "level", "factor", "value", "pert"], sort=False)[
    ["n", "acc", "delta_acc", "qwk", "ser", "omae", "stability"]].mean().reset_index()
lev.to_csv(res / "metrics_by_level.csv", index=False)

# Safe error budget relative to each model's own unperturbed QWK (protocol amendment, config.py)
detail, rows = [], []
pert_rows = summ[summ["factor"] != "none"].copy()
for margin, role in [(C.SAFE_QWK_DROP, "primary"), (C.SAFE_QWK_DROP_SENSITIVITY, "sensitivity")]:
    d = pert_rows[["arch", "condition", "factor", "value", "pert", "qwk_mean", "qwk_drop_mean",
                   "qwk_drop_ci_lo", "qwk_drop_ci_hi"]].copy()
    d.insert(2, "margin", margin)
    d.insert(3, "role", role)
    d["within"] = d["qwk_drop_mean"] <= margin
    d["ci_crosses_margin"] = (d["qwk_drop_ci_lo"] <= margin) & (d["qwk_drop_ci_hi"] > margin)
    detail.append(d)
    for (arch, cond), g in d.groupby(["arch", "condition"], sort=False):
        base_qwk = summ.query("arch == @arch and condition == @cond and factor == 'none'")["qwk_mean"].iloc[0]
        sh = g[g["factor"].str.startswith("shift")].assign(mm=lambda x: x["value"].abs())
        safe, uncertain = 0.0, False   # 0 = not safe even at the smallest tested shift
        for mm, gm in sh.groupby("mm", sort=True):
            worst = gm.loc[gm["qwk_drop_mean"].idxmax()]   # worst of the four directions
            uncertain |= bool(worst["ci_crosses_margin"])
            if not worst["within"]:
                break
            safe = float(mm)
        fails = lambda f: ";".join(f"{v:g}" for v in g[(g["factor"] == f) & ~g["within"]]["value"]) or "none"
        rows.append(dict(arch=arch, condition=cond, margin=margin, role=role, qwk_unperturbed=base_qwk,
                         safe_shift_mm=safe, whole_shift_grid_safe=safe == max(C.TRANSLATION_MM),
                         ci_crosses_margin_up_to_boundary=uncertain,
                         scale_outside_margin=fails("scale"), slice_outside_margin=fails("slice")))
pd.concat(detail).to_csv(res / "safe_budget_detail.csv", index=False)
budget = pd.DataFrame(rows)
budget.to_csv(res / "safe_budget.csv", index=False)
print("Safe error budget (QWK drop vs own unperturbed QWK; safe_shift_mm 0 = fails at the smallest shift):")
print(budget.round(4).to_string(index=False))

show = summ[summ["condition"] == "all"][["arch", "pert", "acc_mean", "delta_acc_mean",
                                          "delta_acc_ci_lo", "delta_acc_ci_hi", "qwk_mean", "qwk_drop_mean", "ser_mean"]]
print("\nPooled over conditions (mean across seeds):")
print(show.round(4).to_string(index=False))
print(f"\nWrote metrics to {res}")
