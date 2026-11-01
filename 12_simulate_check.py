"""Step 12 (EXPLORATORY, added after the frozen analysis): simulate the placement check.

Question: if box-placing software makes slice errors at the rate published for the RSNA 2024
first-place solution, how much grading accuracy is lost, and how much of that loss does a
placement check recover?

No new training and no new predictions: it re-weights the test-set predictions from step 4.

Slice-error mix (first-place write-up, spinal canal stenosis, sagittal T2):
    exact slice 71.08%, one slice off 27.04%, two slices off 1.88%  -> 28.92% wrong slice
Only the slice error is simulated; the published write-up gives no in-plane error rate.

Scenarios, per architecture, mean over the 5 seeds, patient-level bootstrap 95% CI:
  A  expert box               every box on the exact slice (the thesis baseline)
  B  localiser, no check      the error mix above; every grade is used silently
  C  localiser + check        a check flags a share s of the wrong-slice boxes (s = check
                              sensitivity: 100%, 90%, 75%, 50%); flagged boxes are re-placed on
                              the correct slice and graded again by the AI
  D  as C, flagged boxes read by a radiologist (assumed to agree with the expert label)

Reported: accuracy, QWK, severe-error rate (normal/mild <-> severe), missed severe (severe
graded normal/mild), share of wrong-slice boxes that reach the grade unchecked, share of
boxes referred.

Assumptions (state them whenever the numbers are shown):
  * the check is given the true slice error; no detector was built or tested;
  * the error mix is the one published for spinal canal; for other conditions it is
    borrowed (marked "assumed mix");
  * re-placement in C puts the box back on the exact slice;
  * ROIs whose slice neighbours run off the series use the offsets that exist.

Usage:
    python 12_simulate_check.py --work ~/lss-work                 # spinal canal only
    python 12_simulate_check.py --work ~/lss-work --all-conditions
Writes <work>/results/check_simulation.csv (aggregate numbers only, safe to share).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

MIX = {0: 0.7108, 1: 0.2704, 2: 0.0188}       # slice error -> probability
WRONG = MIX[1] + MIX[2]
SENSITIVITIES = [1.0, 0.9, 0.75, 0.5]

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--all-conditions", action="store_true")
ap.add_argument("--n-boot", type=int, default=C.N_BOOTSTRAP)
args = ap.parse_args()
res = Path(args.work) / "results"

cols = ["roi_id", "study_id", "condition", "label", "arch", "seed", "factor", "value", "pred"]
df = pd.read_csv(res / "predictions.csv.gz", usecols=cols)
df = df[(df["factor"] == "none") | (df["factor"] == "slice")]
conds = list(C.CONDITIONS) if args.all_conditions else ["spinal_canal_stenosis"]
df = df[df["condition"].isin(conds)]
# Pool replicates, not seed numbers, as in 05_analyze.py: collapsed runs were replaced by seeds
# 6 and 7, so "seed k" does not cover the same conditions for every architecture.
df["seed"] = df.groupby(["arch", "condition"])["seed"].rank(method="dense").astype(int)
df["k"] = np.where(df["factor"] == "none", 0, df["value"].abs()).astype(int)

# One row per ROI x model: the prediction on the exact slice and the predictions at k = 1, 2
base = df[df["k"] == 0].set_index(["arch", "seed", "roi_id"])[["study_id", "condition", "label", "pred"]]
off = df[df["k"] > 0]


def onehot(pred: np.ndarray) -> np.ndarray:
    return np.eye(3)[pred]


# Probability distribution over predicted grades for each ROI x model and slice error k,
# averaged over the available directions (+k, -k)
dist = {0: pd.DataFrame(onehot(base["pred"].values), index=base.index)}
for k in (1, 2):
    o = off[off["k"] == k]
    p = pd.DataFrame(onehot(o["pred"].values), index=pd.MultiIndex.from_frame(o[["arch", "seed", "roi_id"]]))
    dist[k] = p.groupby(level=[0, 1, 2]).mean().reindex(base.index)
have = dist[1].notna().all(axis=1) & dist[2].notna().all(axis=1)
base = base[have]
D = {k: dist[k][have].values for k in dist}   # each (N, 3)
y = base["label"].values.astype(int)
Y = onehot(y)


def scenario(name: str, s: float = 0.0, flagged_to: str = "ai") -> np.ndarray:
    """Expected distribution over predicted grades per ROI x model, shape (N, 3)."""
    if name == "A":
        return D[0]
    mix = MIX[0] * D[0] + (1 - s) * (MIX[1] * D[1] + MIX[2] * D[2])   # unflagged boxes graded silently
    caught = s * WRONG
    return mix + caught * (D[0] if flagged_to == "ai" else Y)


W = np.array([[(i - j) ** 2 for j in range(3)] for i in range(3)], float) / 4


def qwk(cm: np.ndarray) -> float:
    n = cm.sum()
    exp = np.outer(cm.sum(1), cm.sum(0)) / n
    return 1 - (cm * W).sum() / (exp * W).sum()


def metrics(P: np.ndarray, idx: np.ndarray) -> dict:
    """Metrics for rows idx of the expected-prediction matrix P."""
    yy, PP = y[idx], P[idx]
    cm = np.zeros((3, 3))
    np.add.at(cm, yy, PP)
    sev = yy == 2
    return dict(acc=PP[np.arange(len(yy)), yy].mean(), qwk=qwk(cm),
                ser=(PP[yy == 0, 2].sum() + PP[yy == 2, 0].sum()) / len(yy),
                missed_severe=PP[sev, 0].mean() if sev.any() else np.nan)


rng = np.random.default_rng(C.BOOTSTRAP_SEED)
specs = [("A  expert box", "A", 0.0, "ai", 0.0, 0.0),
         ("B  localiser, no check", "B", 0.0, "ai", WRONG, 0.0)]
for s in SENSITIVITIES:
    specs.append((f"C  check {s:.0%}, re-placed", "C", s, "ai", WRONG * (1 - s), WRONG * s))
specs.append(("D  check 100%, radiologist reads", "D", 1.0, "human", 0.0, WRONG))

rows = []
for cond in conds + (["all"] if len(conds) > 1 else []):
    for arch in C.MODEL_CONFIGS:
        sel_c = (base["condition"].values == cond) if cond != "all" else np.ones(len(base), bool)
        sel = sel_c & (base.index.get_level_values("arch") == arch)
        if not sel.any():
            continue
        seeds = np.unique(base.index.get_level_values("seed")[sel])
        studies = np.unique(base["study_id"].values[sel])
        s_pos = {s: i for i, s in enumerate(studies)}
        boots = rng.multinomial(len(studies), np.full(len(studies), 1 / len(studies)), size=args.n_boot)
        for label, kind, s, to, unchecked, referred in specs:
            P = scenario(kind, s, to)
            point, boot_acc = [], []
            for sd in seeds:
                idx = np.where(sel & (base.index.get_level_values("seed") == sd))[0]
                point.append(metrics(P, idx))
                # patient-level bootstrap of accuracy: weight each ROI by its study's resample count
                st = np.array([s_pos[v] for v in base["study_id"].values[idx]])
                corr = P[idx, y[idx]]
                wts = boots[:, st]
                boot_acc.append((wts @ corr) / wts.sum(1))
            m = pd.DataFrame(point).mean()
            lo, hi = np.percentile(np.mean(boot_acc, 0), [2.5, 97.5])
            rows.append(dict(condition=cond, mix="published" if cond == "spinal_canal_stenosis" else "assumed",
                             arch=arch, scenario=label, acc=m["acc"], acc_ci_lo=lo, acc_ci_hi=hi,
                             qwk=m["qwk"], ser=m["ser"], missed_severe=m["missed_severe"],
                             wrong_slice_unchecked=unchecked, referred=referred, n_roi=int(sel.sum() / len(seeds))))

out = pd.DataFrame(rows)
for (cond, arch), g in out.groupby(["condition", "arch"], sort=False):
    a = g.set_index("scenario")
    base_acc = a.loc["A  expert box", "acc"]
    out.loc[g.index, "acc_lost_pts"] = (base_acc - g["acc"]).values * 100
out.to_csv(res / "check_simulation.csv", index=False)

print("EXPLORATORY (not in the frozen plan). Slice-error mix 71.08 / 27.04 / 1.88% from the "
      "first-place RSNA 2024 write-up;\nthe check is assumed to know the true slice error.\n")
for (cond, arch), g in out.groupby(["condition", "arch"], sort=False):
    tag = "" if cond == "spinal_canal_stenosis" else "  (assumed mix)"
    print(f"{cond.replace('_', ' ')} | {arch} | {g['n_roi'].iloc[0]} test ROIs{tag}")
    print(f"  {'Scenario':<34}{'Accuracy (95% CI)':<24}{'Lost':>7}{'QWK':>7}{'Missed sev.':>12}"
          f"{'Wrong slice graded':>20}{'Referred':>10}")
    for r in g.itertuples(index=False):
        print(f"  {r.scenario:<34}{r.acc:6.1%} ({r.acc_ci_lo:.1%}-{r.acc_ci_hi:.1%})  {r.acc_lost_pts:6.1f}"
              f"{r.qwk:7.3f}{r.missed_severe:12.1%}{r.wrong_slice_unchecked:20.1%}{r.referred:10.1%}")
    print()
print(f"Wrote {res / 'check_simulation.csv'}")
