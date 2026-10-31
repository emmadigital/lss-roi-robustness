"""Step 7 (descriptive, added after step 05): per-grade behaviour of the models.

Not part of the frozen analysis plan; report it as a descriptive check. It answers two
questions the planned endpoints cannot:
  1. Unperturbed: what share of each expert grade does each model predict correctly (recall)?
  2. Under the worst perturbations: which way do the two-grade errors go?
     "overcall" = expert normal/mild, predicted severe; "miss" = expert severe, predicted normal/mild.

Usage:
    python 07_grade_check.py --work ~/lss-work

Prints aggregate tables only and writes <work>/results/grade_check.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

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
df["pert"] = df["factor"] + "=" + df["value"].map(lambda v: f"{v:g}")
SHORT = {"spinal_canal_stenosis": "SCS", "left_neural_foraminal_narrowing": "LNFN",
         "right_neural_foraminal_narrowing": "RNFN", "left_subarticular_stenosis": "LSS",
         "right_subarticular_stenosis": "RSS"}
df["cond"] = df["condition"].map(SHORT)
PERTS = ["none=0", "shift_x_mm=-10", "shift_x_mm=10", "shift_y_mm=-10", "shift_y_mm=10", "slice=-2", "slice=2"]
df = df[df["pert"].isin(PERTS)]

rows = []
for (arch, cond, pert, seed), g in df.groupby(["arch", "cond", "pert", "seed"]):
    r = dict(arch=arch, cond=cond, pert=pert, seed=seed, n=len(g))
    for k, name in enumerate(["normal", "moderate", "severe"]):
        lab = g["label"] == k
        r[f"n_{name}"] = int(lab.sum())
        r[f"recall_{name}"] = (g.loc[lab, "pred"] == k).mean() if lab.any() else float("nan")
        r[f"pred_share_{name}"] = (g["pred"] == k).mean()
    r["overcall"] = ((g["label"] == 0) & (g["pred"] == 2)).mean()
    r["miss"] = ((g["label"] == 2) & (g["pred"] == 0)).mean()
    rows.append(r)
out = pd.DataFrame(rows).groupby(["arch", "cond", "pert"]).mean(numeric_only=True).drop(columns="seed").reset_index()
out.to_csv(res / "grade_check.csv", index=False)

pct = lambda d, cols: (d[cols] * 100).round(1)
base = out[out["pert"] == "none=0"].set_index(["cond", "arch"])
print("1. Unperturbed: recall per expert grade and share of predictions per grade (%, mean over seeds)")
print(pd.concat([base[["n_normal", "n_moderate", "n_severe"]].round(0).astype(int),
                 pct(base, ["recall_normal", "recall_moderate", "recall_severe",
                            "pred_share_moderate", "pred_share_severe"])], axis=1).to_string())
print("\n2. Two-grade errors split by direction (% of all ROIs, mean over seeds)")
two = out.pivot_table(index=["cond", "arch"], columns="pert", values=["overcall", "miss"])[
    [(m, p) for m in ["overcall", "miss"] for p in PERTS]]
print((two * 100).round(1).to_string())
print(f"\nWrote {res / 'grade_check.csv'}")
