"""Step 5: compute the protocol endpoints from the perturbed predictions.

Usage:
    python 05_analyze.py --work ~/lss-work

Writes to <work>/results/:
  metrics_by_seed.csv    every endpoint per architecture x seed x condition x perturbation
  metrics_summary.csv    mean and SD across seeds, plus patient-level bootstrap 95% CIs for
                         the primary endpoint (accuracy lost) and the severe-error-rate change
  metrics_by_level.csv   the same endpoints stratified by spinal level (mean across seeds)
  safe_budget.csv        largest shift whose QWK stays at or above config.BENCHMARK_QWK (if set)

Endpoints (protocol Sec. 6). Every perturbed prediction is paired with the SAME model's
unperturbed prediction on the SAME ROI, so slice offsets that run off the series are
dropped from both sides.
  acc            exact agreement with the expert label
  delta_acc      acc(perturbed) - acc(unperturbed)          <- primary endpoint
  qwk / delta_qwk  quadratic weighted kappa vs the expert label
  ser            severe-error rate: |label - pred| == 2 (normal/mild <-> severe)
  omae           ordinal mean absolute error
  stability      perturbed pred == unperturbed pred (stability, not accuracy)
  drift1         perturbed pred moves exactly one grade from the unperturbed pred
"""
from __future__ import annotations

import argparse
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

# Patient-level (study) bootstrap for delta_acc and delta_ser, averaged over seeds
rng = np.random.default_rng(C.BOOTSTRAP_SEED)
dfx["d_acc"] = dfx["correct"] - dfx["correct_base"]
dfx["d_ser"] = dfx["severe_err"] - dfx["severe_err_base"]
studies = np.sort(df["study_id"].unique())
s_pos = {s: i for i, s in enumerate(studies)}
W = rng.multinomial(len(studies), np.full(len(studies), 1 / len(studies)), size=C.N_BOOTSTRAP)  # (B, S)
ci_rows = []
for keys, g in dfx.groupby(g2, sort=False):
    per_seed = []
    for _, gs in g.groupby("seed"):
        agg = gs.groupby("study_id")[["d_acc", "d_ser"]].sum()
        cnt = gs.groupby("study_id").size()
        cols = np.array([s_pos[s] for s in agg.index])
        num_a = W[:, cols] @ agg["d_acc"].values
        num_s = W[:, cols] @ agg["d_ser"].values
        den = W[:, cols] @ cnt.values
        with np.errstate(invalid="ignore", divide="ignore"):
            per_seed.append(np.stack([num_a / den, num_s / den]))
    boot = np.nanmean(np.stack(per_seed), axis=0)  # (2, B), mean over seeds
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=1)
    ci_rows.append(dict(zip(g2, keys)) | dict(delta_acc_ci_lo=lo[0], delta_acc_ci_hi=hi[0],
                                              delta_ser_ci_lo=lo[1], delta_ser_ci_hi=hi[1]))
summ = summ.merge(pd.DataFrame(ci_rows), on=g2, how="left")
summ.to_csv(res / "metrics_summary.csv", index=False)

# Stratified by spinal level (mean across seeds)
lev = df.groupby(["arch", "seed", "condition", "level", "factor", "value", "pert"], sort=False) \
        .apply(endpoint_row, include_groups=False).reset_index()
lev = lev.groupby(["arch", "condition", "level", "factor", "value", "pert"], sort=False)[
    ["n", "acc", "delta_acc", "qwk", "ser", "omae", "stability"]].mean().reset_index()
lev.to_csv(res / "metrics_by_level.csv", index=False)

# Safe error budget against the human benchmark
if C.BENCHMARK_QWK is not None:
    rows = []
    sh = summ[summ["factor"].str.startswith("shift")].copy()
    sh["mm"] = sh["value"].abs()
    # Rule: the largest shift such that this shift and every smaller one keep QWK
    # (worst of the 4 directions, mean over seeds) at or above the benchmark.
    for (arch, cond), g in sh.groupby(["arch", "condition"]):
        base_qwk = summ.query("arch == @arch and condition == @cond and factor == 'none'")["qwk_mean"].iloc[0]
        worst = g.groupby("mm")["qwk_mean"].min().sort_index()
        safe = None if base_qwk < C.BENCHMARK_QWK else 0.0  # None = below benchmark even unperturbed
        if safe is not None:
            for mm, q in worst.items():
                if q < C.BENCHMARK_QWK:
                    break
                safe = mm
        rows.append(dict(arch=arch, condition=cond, benchmark_qwk=C.BENCHMARK_QWK,
                         qwk_unperturbed=base_qwk, safe_shift_mm=safe))
    pd.DataFrame(rows).to_csv(res / "safe_budget.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
else:
    print("BENCHMARK_QWK not set in config.py: safe_budget.csv not written.")

show = summ[summ["condition"] == "all"][["arch", "pert", "acc_mean", "delta_acc_mean",
                                          "delta_acc_ci_lo", "delta_acc_ci_hi", "qwk_mean", "ser_mean"]]
print("\nPooled over conditions (mean across seeds):")
print(show.round(4).to_string(index=False))
print(f"\nWrote metrics to {res}")
