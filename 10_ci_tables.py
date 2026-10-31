"""Step 10 (descriptive, added 31 Oct 2026 for the thesis): confidence intervals for the
absolute endpoints, by condition and by spinal level.

Step 05 reports bootstrap CIs for the CHANGES (accuracy lost, QWK drop, severe-error change).
The thesis also reports the absolute values (accuracy, QWK, O-MAE, severe-error rate,
stability, drift) with 95% CIs, overall and per spinal level. This script adds them. It is
not part of the frozen analysis plan, uses the same patient-level bootstrap as step 05
(1,000 resamples of test studies, seed 2026, row 0 = original sample), reads
results/predictions.csv.gz only and changes no existing file.

For each architecture x condition (and all conditions pooled) x perturbation, and again
x spinal level, every statistic is computed per seed on the bootstrap-weighted studies and
averaged over the 5 seeds; the 95% CI is the 2.5th-97.5th percentile over resamples.

Usage:
    python 10_ci_tables.py --work ~/lss-work
Writes <work>/results/ci_by_condition.csv and <work>/results/ci_by_level.csv
(aggregate numbers only; safe to copy into records/results/).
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
warnings.simplefilter("ignore", RuntimeWarning)

df = pd.read_csv(res / "predictions.csv.gz",
                 usecols=["roi_id", "study_id", "condition", "level", "label", "arch", "seed",
                          "factor", "value", "pred"])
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
df["correct"] = (df["pred"] == df["label"]).astype(np.int8)
df["abserr"] = (df["pred"] - df["label"]).abs().astype(np.int8)
df["severe"] = (df["abserr"] == 2).astype(np.int8)
df["stable"] = (df["pred"] == df["pred_base"]).astype(np.int8)
df["drift1"] = ((df["pred"] - df["pred_base"]).abs() == 1).astype(np.int8)
df["cell"] = (df["label"] * 3 + df["pred"]).astype(np.int8)
df_all = df.copy()
df_all["condition"] = "all"
dfx = pd.concat([df, df_all], ignore_index=True)

studies = np.sort(df["study_id"].unique())
s_pos = pd.Series(np.arange(len(studies)), index=studies)
rng = np.random.default_rng(C.BOOTSTRAP_SEED)
W = rng.multinomial(len(studies), np.full(len(studies), 1 / len(studies)), size=C.N_BOOTSTRAP)
W = np.vstack([np.ones(len(studies), dtype=W.dtype), W]).astype(float)   # row 0 = point estimate
WQ = np.array([[(i - j) ** 2 for j in range(3)] for i in range(3)], float).ravel() / 4
SUMS = ["correct", "abserr", "severe", "stable", "drift1"]


def qwk_from_counts(cm: np.ndarray) -> np.ndarray:
    m = cm.reshape(-1, 3, 3)
    n = m.sum(axis=(1, 2))
    exp = np.einsum("bi,bj->bij", m.sum(2), m.sum(1)).reshape(-1, 9) / n[:, None]
    return 1 - (cm @ WQ) / (exp @ WQ)


def stats(g: pd.DataFrame) -> dict[str, np.ndarray]:
    """Every statistic for every bootstrap row, averaged over seeds."""
    per_seed = {k: [] for k in ["acc", "qwk", "omae", "ser", "stability", "drift1"]}
    for _, gs in g.groupby("seed"):
        agg = gs.groupby("study_id")[SUMS].sum()
        agg["n"] = gs.groupby("study_id").size()
        mat = np.zeros((len(studies), len(SUMS) + 1))
        mat[s_pos[agg.index].values] = agg[SUMS + ["n"]].values
        tot = W @ mat                                    # (B+1, 6)
        n = tot[:, -1]
        per_seed["acc"].append(tot[:, 0] / n)
        per_seed["omae"].append(tot[:, 1] / n)
        per_seed["ser"].append(tot[:, 2] / n)
        per_seed["stability"].append(tot[:, 3] / n)
        per_seed["drift1"].append(tot[:, 4] / n)
        cm = np.zeros((len(studies), 9))
        t = gs.groupby(["study_id", "cell"]).size().unstack(fill_value=0).reindex(columns=range(9), fill_value=0)
        cm[s_pos[t.index].values] = t.values
        per_seed["qwk"].append(qwk_from_counts(W @ cm))
    return {k: np.nanmean(v, axis=0) for k, v in per_seed.items()}


def table(by: list[str]) -> pd.DataFrame:
    rows = []
    for keys, g in dfx.groupby(by, sort=False):
        r = dict(zip(by, keys))
        one = g[(g["seed"] == g["seed"].iloc[0]) & (g["arch"] == g["arch"].iloc[0])]
        r["n_rois"] = len(one)
        for k, name in enumerate(["normal_mild", "moderate", "severe"]):   # expert grade mix
            r[f"n_{name}"] = int((one["label"] == k).sum())
        r["n_seeds"] = g["seed"].nunique()
        for name, v in stats(g).items():
            b = v[1:][~np.isnan(v[1:])]
            r[name] = v[0]
            r[f"{name}_ci_lo"], r[f"{name}_ci_hi"] = (np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan))
        rows.append(r)
    return pd.DataFrame(rows)


by_cond = table(["arch", "condition", "pert"])
by_cond.to_csv(res / "ci_by_condition.csv", index=False)
print(f"Wrote {res / 'ci_by_condition.csv'} ({len(by_cond)} rows)")
by_level = table(["arch", "condition", "level", "pert"])
by_level.to_csv(res / "ci_by_level.csv", index=False)
print(f"Wrote {res / 'ci_by_level.csv'} ({len(by_level)} rows)")

pd.set_option("display.width", 200)
show = by_cond[by_cond["pert"] == "none=0"][["arch", "condition", "n_rois", "acc", "acc_ci_lo", "acc_ci_hi",
                                              "qwk", "qwk_ci_lo", "qwk_ci_hi", "omae"]]
print("\nUnperturbed, by condition (point estimate = mean over seeds; 95% CI from patient bootstrap):")
print(show.round(3).to_string(index=False))
