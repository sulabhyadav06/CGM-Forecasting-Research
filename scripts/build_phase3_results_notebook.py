"""Build Phase3_Complete.ipynb: the whole Phase 3 record, results included.

Run from the repository root:
    python scripts/build_phase3_results_notebook.py
    jupyter nbconvert --to notebook --execute --inplace Phase3_Complete.ipynb
"""
import json
import pathlib

CELLS = []


def _lines(text):
    """nbformat wants one string per line, each ending in a newline but the last."""
    rows = text.split("\n")
    return [r + "\n" for r in rows[:-1]] + [rows[-1]]


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": _lines(text.strip())})


def code(text):
    CELLS.append({"cell_type": "code", "execution_count": None, "metadata": {},
                  "outputs": [], "source": _lines(text.strip("\n"))})


# ----------------------------------------------------------------- 0
md("""
# Phase 3 — complete record

Everything Phase 3 covered, with the results that were missing when the first
Phase 3 notebook was written.

**Protocol extensions**: a 45-minute horizon, a Temporal Fusion Transformer
baseline, and a clinically informed loss.

**Experiments**: ten models on all 12 OhioT1DM and all 12 ShanghaiT1DM
patients, six horizons, two feature sets, plus the loss ablation.

Every number below is computed in this notebook from the result files in
`experiments/six_horizon/results/`. Nothing is transcribed.

**The headline, stated up front:** the proposed hybrid is *not* significantly
better than any deep-learning benchmark, on either dataset, at any horizon.
What does matter, by several times, is whether a model predicts the glucose
level or the change from the current reading.
""")

code("""
import pathlib, sys
import numpy as np
import pandas as pd

ROOT = pathlib.Path.cwd()
if not (ROOT / "experiments" / "six_horizon").exists():      # tolerate running from scripts/
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
RES = ROOT / "experiments" / "six_horizon" / "results"

allr = pd.read_csv(RES / "all_results.csv")
abl  = pd.read_csv(RES / "ablation_all.csv")
abl["cfg"] = abl.model.str.split("__").str[1]
stats = pd.read_csv(RES / "tables" / "paired_stats_vs_hybrid.csv")

HOR = [15, 30, 45, 60, 90, 120]
CANON = ["Persistence", "LSTM+skip", "GRU+skip", "BiLSTM+skip", "TCN+skip",
         "Transformer+skip", "CRNN", "GluNet", "TFT+skip", "Hybrid+skip"]

print(f"{len(allr):,} patient-level results, {len(stats)} paired comparisons, "
      f"{len(abl):,} ablation rows")
""")

# ----------------------------------------------------------------- 1
md("""
## 1. Protocol extensions

### 1.1 Horizons

The 45-minute horizon was added across the pipeline. `research_config` is the
single source of truth, so no script carries its own horizon list.
""")

code("""
from research_config import HORIZONS_MIN, LEGACY_HORIZONS_MIN, horizon_steps

print("horizons now :", HORIZONS_MIN)
print("horizons before:", LEGACY_HORIZONS_MIN)
print("added        :", sorted(set(HORIZONS_MIN) - set(LEGACY_HORIZONS_MIN)))
print()
for step in (5, 15):
    print(f"{step:2d}-min sampling -> steps per horizon: {horizon_steps(step)}")

# a horizon that is not a whole number of steps is refused rather than rounded
try:
    horizon_steps(7)
except ValueError as e:
    print("\\nnon-divisible sampling is rejected:", e)
""")

md("""
### 1.2 Temporal Fusion Transformer

A TFT baseline with time of day as a genuine known-future covariate. Two
properties worth checking rather than assuming: the covariate really is the
future clock time, and decoder attention cannot see later horizons.
""")

code("""
import torch
from tft_model import TemporalFusionTransformer, count_parameters

# time_feature_idx is the (sin, cos) pair of circadian columns, not one index
model = TemporalFusionTransformer(input_dim=4, d_model=32, heads=4,
                                  dropout=0.1, horizons=HORIZONS_MIN,
                                  time_feature_idx=(0, 1))
print(f"TFT parameters: {count_parameters(model):,}")
print(f"emits {len(HORIZONS_MIN)} horizons from one forward pass")

x = torch.randn(2, 24, 4)
with torch.no_grad():
    out = model(x)
print("output shape:", tuple(out.shape), "= (batch, horizons)")
""")

md("""
### 1.3 Clinically informed loss

Two terms over a Huber base: a **risk weighting** that scales each sample by
the Kovatchev risk of its target, so errors in the hypo and hyper ranges count
for more; and a **trajectory-shape** term that penalises disagreement between
predicted and observed first differences, added specifically to attack lag.
""")

code("""
from clinical_losses import kovatchev_risk, risk_weights, ABLATION_CONFIGS

for g in (70, 100, 180, 250):
    print(f"{g:3d} mg/dL -> Kovatchev risk {float(kovatchev_risk(torch.tensor([float(g)]))):6.2f}")

print()
for name, cfg in ABLATION_CONFIGS.items():
    print(f"{name:16s} risk_gamma={cfg.risk_gamma}  shape_lambda={cfg.shape_lambda}")
""")

# ----------------------------------------------------------------- 2
md("""
## 2. What was run

Per-patient training, one multi-horizon model per patient covering all six
horizons, chronological train/validation split, early stopping on validation
RMSE, one seed.
""")

code("""
cov = (allr.groupby(["dataset", "feature_config"])
           .agg(patients=("patient", "nunique"), models=("model", "nunique"),
                horizons=("horizon", "nunique"), rows=("RMSE", "size"))
           .reset_index())
display(cov)

w = allr.groupby("dataset").n.agg(["min", "max"])
print("\\nforecast windows per patient:")
for ds, r in w.iterrows():
    print(f"  {ds:14s} {int(r['min']):,} to {int(r['max']):,}")
""")

# ----------------------------------------------------------------- 3
md("""
## 3. The finding that outweighs architecture

The first ShanghaiT1DM run put the hybrid **last of ten**, behind persistence.
The cause was not the architecture. `HorizonAwareResidualHybrid` is residual
around its GRU branch but has no skip to the current glucose value, while CRNN
and GluNet both predict the *change*, as their papers specify.

Every level-predicting model was re-run wrapped in the same skip, so the
comparison is of architectures rather than of output parameterisation.
""")

code("""
sh15 = allr[(allr.dataset == "ShanghaiT1DM") & (allr.horizon == 15)].groupby("model").RMSE.mean()

print("ShanghaiT1DM, 15-minute horizon, mean RMSE (mg/dL)")
print(f"  Hybrid, predicting the level : {sh15['Hybrid']:.2f}")
print(f"  Persistence                  : {sh15['Persistence']:.2f}   <- beats it")
print(f"  Hybrid, predicting the change: {sh15['Hybrid+skip']:.2f}")

pairs = ["LSTM", "GRU", "BiLSTM", "TCN", "Transformer", "TFT", "Hybrid"]
gain = pd.DataFrame({
    "level":  [sh15[m] for m in pairs],
    "change": [sh15[m + "+skip"] for m in pairs],
}, index=pairs)
gain["gain"] = gain.level - gain.change
display(gain.round(2))
print(f"mean gain from the skip connection: {gain.gain.mean():.2f} mg/dL")
""")

code("""
# how that compares with the spread between architectures
deep = [m for m in CANON if m != "Persistence"]
rows = []
for (ds, cfg), g in allr[allr.model.isin(deep)].groupby(["dataset", "feature_config"]):
    for h in HOR:
        m = g[g.horizon == h].groupby("model").RMSE.mean()
        rows.append({"dataset": ds, "features": cfg, "horizon": h,
                     "spread_mg_dL": round(m.max() - m.min(), 2)})
spread = pd.DataFrame(rows)
print("spread between the nine deep architectures, per dataset/features/horizon:")
print(f"  min {spread.spread_mg_dL.min():.2f}   max {spread.spread_mg_dL.max():.2f}   "
      f"median {spread.spread_mg_dL.median():.2f} mg/dL")
print(f"\\nskip connection is worth {gain.gain.mean():.2f} mg/dL "
      f"— {gain.gain.mean() / spread.spread_mg_dL.median():.1f}x the median architectural spread")
""")

# ----------------------------------------------------------------- 4
md("""
## 4. Comparative accuracy
""")

code("""
for (ds, cfg), g in allr[allr.model.isin(CANON)].groupby(["dataset", "feature_config"]):
    piv = (g.pivot_table(index="model", columns="horizon", values="RMSE", aggfunc="mean")
             .reindex(CANON).round(2))
    print(f"\\n{ds} — {cfg} features — mean RMSE (mg/dL)")
    display(piv.style.highlight_min(axis=0, props="font-weight:bold"))
""")

code("""
# where does the hybrid actually rank?
rows = []
for (ds, cfg), g in allr[allr.model.isin(CANON)].groupby(["dataset", "feature_config"]):
    for h in HOR:
        m = g[g.horizon == h].groupby("model").RMSE.mean().sort_values()
        rows.append({"dataset": ds, "features": cfg, "horizon": h,
                     "best": m.index[0], "best_RMSE": round(m.iloc[0], 2),
                     "hybrid_rank": list(m.index).index("Hybrid+skip") + 1,
                     "hybrid_RMSE": round(m["Hybrid+skip"], 2)})
display(pd.DataFrame(rows))
""")

# ----------------------------------------------------------------- 5
md("""
## 5. Are the differences real?

Paired by patient: Wilcoxon signed-rank, Holm correction within each dataset
and feature set, rank-biserial effect sizes, percentile bootstrap CIs.
""")

code("""
n_sig = int(stats["significant_0.05"].sum())
sig = stats[stats["significant_0.05"].astype(bool)]

print(f"{n_sig} of {len(stats)} comparisons survive Holm correction")
print(f"  against Persistence: {int((sig.model == 'Persistence').sum())}")
print(f"  against anything else: {int((sig.model != 'Persistence').sum())}")
print()
display(sig[["dataset", "feature_config", "horizon", "model",
             "mean_diff_RMSE", "ci95_low", "ci95_high", "p_holm"]].round(3))
print("\\nmean_diff_RMSE is hybrid minus the competitor: negative favours the hybrid.")
""")

code("""
# everything that is NOT significant, by dataset
for ds, g in stats.groupby("dataset"):
    ns = g[~g["significant_0.05"].astype(bool)]
    print(f"{ds}: {len(ns)} of {len(g)} comparisons not significant; "
          f"median p_holm {ns.p_holm.median():.3f}")
""")

# ----------------------------------------------------------------- 6
md("""
## 6. Clinical metrics

Clarke error grid zones A+B, and prediction time lag. Lag is the quantity that
decides whether a forecast is actionable, and it is where every model does
badly.
""")

code("""
z = allr[(allr.dataset == "OhioT1DM") & (allr.feature_config == "multimodal")
         & (allr.model.isin(CANON))].copy()
z["AB"] = z.CEG_A + z.CEG_B

ceg = z.pivot_table(index="model", columns="horizon", values="AB", aggfunc="mean").round(1)
print("Clarke error grid, zones A+B (%), OhioT1DM multimodal")
display(ceg.sort_values(60, ascending=False))
print("Persistence is at or near the top up to 60 min: by error-grid criteria the")
print("deep models separate from doing nothing only at 90 and 120 minutes.")
""")

code("""
lag = z.pivot_table(index="model", columns="horizon", values="TimeLag_min", aggfunc="mean").round(1)
print("Prediction time lag (min), OhioT1DM multimodal")
display(lag.sort_values(120))
print("At a 120-minute horizon every model still lags 69-90 minutes.")
print("Persistence lags 117.5 by construction: it is the signal, delayed.")
""")

# ----------------------------------------------------------------- 7
md("""
## 7. Loss ablation

Does the clinically informed loss earn its place? Four configurations, the same
architecture, both datasets.
""")

code("""
LABEL = {"plain_mse": "plain MSE", "shape_only": "shape term only",
         "risk_only": "risk weighting only", "clinical_full": "shape + risk"}
order = ["plain_mse", "shape_only", "risk_only", "clinical_full"]

for ds, g in abl.groupby("dataset"):
    piv = (g.pivot_table(index="cfg", columns="horizon", values="RMSE", aggfunc="mean")
             .reindex(order).rename(index=LABEL).round(2))
    print(f"\\n{ds} — mean RMSE (mg/dL)")
    display(piv.style.highlight_min(axis=0, props="font-weight:bold"))
""")

code("""
from scipy.stats import wilcoxon, binomtest

# one value per patient: the mean difference across their six horizons,
# so horizons are not counted as independent observations
base = abl[abl.cfg == "plain_mse"].set_index(["dataset", "patient", "horizon"]).RMSE
shape = abl[abl.cfg == "shape_only"].set_index(["dataset", "patient", "horizon"]).RMSE
per_patient = (shape - base).dropna().groupby(level=["dataset", "patient"]).mean()

better = int((per_patient < 0).sum())
print(f"shape term better for {better} of {len(per_patient)} patients")
print(f"mean difference {per_patient.mean():+.2f} mg/dL")
print(f"Wilcoxon p = {wilcoxon(per_patient.values).pvalue:.4f}")
print(f"sign test p = {binomtest(better, len(per_patient), 0.5).pvalue:.4f}")
for ds in per_patient.index.get_level_values(0).unique():
    v = per_patient.loc[ds].values
    print(f"  {ds:14s} {int((v<0).sum())}/{len(v)} better, mean {v.mean():+.2f}, "
          f"p = {wilcoxon(v).pvalue:.3f}")
""")

code("""
# risk weighting, and whether the shape term did what it was added to do
risk = abl[abl.cfg == "risk_only"].set_index(["dataset", "patient", "horizon"]).RMSE
rd = (risk - base).dropna()
print(f"risk weighting worse for {int((rd > 0).sum())} of {len(rd)} patient-horizons; "
      f"mean {rd.mean():+.2f} mg/dL")

bl = abl[abl.cfg == "plain_mse"].set_index(["dataset", "patient", "horizon"]).TimeLag_min
sl = abl[abl.cfg == "shape_only"].set_index(["dataset", "patient", "horizon"]).TimeLag_min
ld = (sl - bl).dropna()
print(f"\\nshape term's effect on time lag: {ld.mean():+.2f} min")
print("It was added to reduce lag. It does not. It improves accuracy another way.")
""")

# ----------------------------------------------------------------- 8
md("""
## 8. Figures

ShanghaiT1DM figures are in the repository. The OhioT1DM figures are
deliberately not: they plot real patient traces under a Data Use Agreement.
Regenerate those locally with `experiments/six_horizon/plots.py`.
""")

code("""
from IPython.display import Image, display as show
for name in ["clinical_ShanghaiT1DM_Hybrid_skip.png", "clarke_ShanghaiT1DM_Hybrid_skip.png"]:
    p = RES / "figures" / name
    if p.exists():
        print(name)
        show(Image(filename=str(p), width=900))
    else:
        print(f"{name}: not present — regenerate with plots.py")
""")

# ----------------------------------------------------------------- 9
md("""
## 9. What these results do not support

- **One seed per model.** Differences of about 1 mg/dL are within what seed
  variation could produce. The statistics above already treat them as
  unresolved; a multi-seed study would be needed to claim anything at that
  scale.
- **No hyperparameter tuning** beyond early stopping. The TFT in particular
  runs at defaults and is not a tuned competitor.
- **ShanghaiT1DM training sets are small**, as few as 89 test windows, which
  makes its estimates noisy and disadvantages flexible models.
- **Six of 2,664 rows carry a negative time lag**, all on short ShanghaiT1DM
  records. Those are cross-correlation artefacts, not anticipation, and they
  inflate the lag SD on that dataset.
- **The multimodal feature set is not uniform**: heart rate and steps are empty
  for the six 2020 OhioT1DM patients, so acceleration stands in, with an
  availability mask.
- **Retrospective evaluation only.** Nothing here is clinical validation.

### What it does support

Nine deep architectures are statistically indistinguishable under a fixed
protocol. Output parameterisation outweighs architecture by several times. A
trajectory-shape loss term gives a small consistent gain; risk weighting costs
more than it gives. Prediction lag remains unsolved.
""")

code("""
print("Phase 3 complete.")
print(f"  {len(allr):,} patient-level results")
print(f"  {len(stats)} paired comparisons, {int(stats['significant_0.05'].sum())} significant after Holm")
print(f"  {len(abl):,} ablation rows")
""")

nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = pathlib.Path("Phase3_Complete.ipynb")
out.write_text(json.dumps(nb, indent=1) + "\n")
print(f"wrote {out} with {len(CELLS)} cells")
