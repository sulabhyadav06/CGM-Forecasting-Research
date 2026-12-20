"""Build Phase3_Protocol_Extensions.ipynb for the CGM forecasting repo."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
co = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Phase 3 — Protocol extensions: 45-minute horizon, TFT baseline, clinical loss

**Status:** code complete and tested; **no experimental results yet.** Every results
table below is an empty placeholder to be filled after the runs on OhioT1DM and
ShanghaiT1DM. Nothing in this notebook should be quoted as a finding.

This notebook documents three gaps between the agreed research plan and the code as
it stood, and the changes that close them. It is self-contained: every cell here runs
without the datasets, because it uses synthetic tensors to demonstrate behaviour.

| # | Gap in the research plan | Status |
|---|---|---|
| 1 | Plan specifies 15/30/**45**/60/90/120 min; every runner hard-coded 15/30/60/90/120 | closed |
| 2 | TFT deferred in `multimodel_architecture_compare.py` for lack of known-future covariates | closed |
| 3 | Plan asks for a clinically informed loss; none existed | closed |
| 4 | CI ran `unittest discover`, which collected 6 of the tests | closed |
""")

md(r"""
## 0. Environment check

The repository modules import without the OhioT1DM data. Nothing below reads patient data.
""")

co(r"""
import sys, pathlib

# Run from the repository root.
ROOT = pathlib.Path.cwd()
if not (ROOT / "research_config.py").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import matplotlib
import matplotlib.pyplot as plt

print("repository :", ROOT)
print("python     :", sys.version.split()[0])
print("torch      :", torch.__version__)
print("matplotlib :", matplotlib.__version__)
""")

md(r"""
## 1. Forecasting horizons

Before this change the horizon list appeared as a literal in 17 files. That is how the
45-minute horizon came to be missing from all of them: there was no single place to
change. `research_config.py` now holds it once.

`horizon_steps()` refuses a horizon that is not an exact multiple of the sampling
interval. Silently truncating, say, 20 minutes on a 15-minute grid would shift every
target by 5 minutes and corrupt the evaluation without any visible error.
""")

co(r"""
from research_config import (
    HORIZONS_MIN,
    LEGACY_HORIZONS_MIN,
    OHIO_STEP_MIN,
    SHANGHAI_STEP_MIN,
    horizon_steps,
)

print("horizons (min)        :", HORIZONS_MIN)
print("OhioT1DM steps  (5min):", horizon_steps(OHIO_STEP_MIN))
print("Shanghai  steps (15min):", horizon_steps(SHANGHAI_STEP_MIN))
print("legacy set for old checkpoints:", LEGACY_HORIZONS_MIN)

try:
    horizon_steps(SHANGHAI_STEP_MIN, [20])
except ValueError as exc:
    print("\nrejects a non-multiple horizon, as intended:\n ", exc)
""")

md(r"""
### Loading a model trained before this change

Checkpoints trained on five horizons still load, by passing the legacy list explicitly.
The architecture is unchanged; only the number of output heads differs.
""")

co(r"""
from hybrid_models_v2 import HorizonAwareResidualHybrid

new_model = HorizonAwareResidualHybrid(input_dim=8, d_model=32)
old_model = HorizonAwareResidualHybrid(input_dim=8, d_model=32,
                                       horizons=LEGACY_HORIZONS_MIN)

x = torch.randn(4, 24, 8)
print("default (6 horizons):", tuple(new_model(x).shape))
print("legacy  (5 horizons):", tuple(old_model(x).shape))
""")

md(r"""
## 2. Temporal Fusion Transformer baseline

`multimodel_architecture_compare.py` excluded TFT with the note that it *"needs
static/known-future covariate handling"*. `tft_model.py` supplies that handling.

TFT matters here because it is the closest published competitor to this project's
adaptive TCN/GRU/Transformer hybrid: it is also multi-horizon, it also learns
per-variable importance, and it also uses gating. The difference the hybrid must
demonstrate is that gating between **architecturally distinct branches**, conditioned
on the horizon, beats decoding every horizon from one backbone.

**The only known-future quantity is the clock.** The time of day at each target time is
obtained by exact rotation of the circadian (sin, cos) pair observed at the prediction
time. No future glucose, insulin, meal or activity value is used anywhere.
""")

co(r"""
import math
from tft_model import TemporalFusionTransformer, count_parameters

LOOKBACK, N_FEATURES = 24, 8
TIME_IDX = (6, 7)          # positions of (sin, cos) time-of-day in the feature vector

torch.manual_seed(0)
tft = TemporalFusionTransformer(
    input_dim=N_FEATURES,
    d_model=64,
    heads=4,
    horizons=HORIZONS_MIN,
    time_feature_idx=TIME_IDX,
)

x = torch.randn(16, LOOKBACK, N_FEATURES)
prediction, variable_weights, attention = tft(x, return_weights=True)

print("prediction shape      :", tuple(prediction.shape), " (batch, horizons)")
print("variable weights      :", tuple(variable_weights.shape), "sum =",
      float(variable_weights.sum(-1).mean().detach()))
print("trainable parameters  :", f"{count_parameters(tft):,}")
""")

md(r"""
### Verification: the future covariate is the true clock time

Set the last observed step to 08:00 and read off the decoder's known-future input.
""")

co(r"""
minutes_now = 8 * 60
x_clock = torch.randn(1, LOOKBACK, N_FEATURES)
x_clock[:, -1, TIME_IDX[0]] = math.sin(2 * math.pi * minutes_now / 1440)
x_clock[:, -1, TIME_IDX[1]] = math.cos(2 * math.pi * minutes_now / 1440)

future = tft.future_covariates(x_clock)

print(f"{'horizon':>8}  {'decoded clock':>14}  {'expected':>10}")
for j, h in enumerate(HORIZONS_MIN):
    angle = math.atan2(float(future[0, j, 0]), float(future[0, j, 1])) % (2 * math.pi)
    decoded = round(angle / (2 * math.pi) * 1440)      # round, do not truncate
    expected = (minutes_now + h) % 1440
    assert decoded == expected, (decoded, expected)
    print(f"{h:>6} m  {decoded//60:>9}:{decoded%60:02d}  "
          f"{expected//60:>7}:{expected%60:02d}")
""")

md(r"""
### Verification: decoder attention is causal

Each horizon may attend to the whole observed window and to earlier horizons, never to a
later one. The upper triangle of the decoder block must be exactly zero.
""")

co(r"""
n_h = len(HORIZONS_MIN)
future_block = attention[:, :, LOOKBACK:].detach()
upper = torch.triu(future_block.mean(0), diagonal=1)

print("max attention to a LATER horizon:", float(upper.abs().max()))
print("causal:", bool(upper.abs().max() < 1e-6))
""")

md(r"""
## 3. Clinically informed loss

Two separate ideas, each switchable for the ablation table.

**Risk weighting.** Mean squared error treats a 20 mg/dL error at 80 mg/dL and at
250 mg/dL alike, although only the first is likely to change what a patient does. Each
residual is weighted by the Kovatchev blood-glucose risk of the **reference** value.
Weighting by the reference rather than the prediction matters: a model cannot lower its
loss by predicting into a low-weight region.

**Trajectory-shape term.** A model trained on pointwise error alone is rewarded for
tracking the last observed value, which appears as prediction lag — the forecast
reproduces the reference curve shifted later in time. This term penalises the error in
the predicted *change* between consecutive horizons. The repository already measures the
effect, with `time_lag_minutes()` in `clinical_metrics.py`.

$$\mathcal{L}=\underbrace{\frac{\sum_{t,h} m_{t,h}\, w(y_{t+h})\,\ell_\delta(\hat y,y)}{\sum_{t,h} m_{t,h}}}_{\text{risk-weighted Huber}}
\;+\;\lambda\underbrace{\big[(\hat y_{h_j}-\hat y_{h_{j-1}})-(y_{h_j}-y_{h_{j-1}})\big]^2}_{\text{trajectory shape}}$$

with $w(y)=1+\gamma\min\!\big(r(y)/r(70),\,4\big)$ and $r(\cdot)$ the Kovatchev risk.
""")

co(r"""
from clinical_losses import (
    ABLATION_CONFIGS,
    ClinicalLossConfig,
    ClinicalMultiHorizonLoss,
    kovatchev_risk,
    risk_weights,
)

for glucose in (40, 70, 112.5, 180, 300):
    r = float(kovatchev_risk(torch.tensor([float(glucose)])))
    w = float(risk_weights(torch.tensor([float(glucose)]), gamma=1.0))
    print(f"{glucose:>6} mg/dL   risk {r:6.2f}   loss weight {w:5.2f}")
""")

md("### Figure 1 — how the loss weight varies with reference glucose")

co(r"""
# Figure style: single journal column (89 mm), smallest text 7 pt, open frame.
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "figure.dpi": 150, "savefig.dpi": 400, "savefig.bbox": "tight",
})

HYPO, HYPER = 70.0, 180.0
grid = torch.linspace(40, 350, 400)
weights = risk_weights(grid, gamma=1.0).numpy()

fig, ax = plt.subplots(figsize=(3.5, 2.6))
ax.axvspan(40, HYPO, color="#fff3a6", zorder=0, lw=0)
ax.axvspan(HYPER, 350, color="#f9b4b4", zorder=0, lw=0)
ax.plot(grid.numpy(), weights, color="#1a4f8a", lw=2, zorder=3)

# Headroom so the band labels never sit on the curve.
ax.set_ylim(0.8, float(weights.max()) * 1.22)
label_y = ax.get_ylim()[1] * 0.96
for x_pos, text in ((55, "hypo"), (125, "target range"), (265, "hyper")):
    ax.text(x_pos, label_y, text, ha="center", va="top",
            fontsize=8, color="#6B6B6B")

ax.set_xlabel("Reference glucose (mg/dL)")
ax.set_ylabel("Loss weight $w(y)$")
ax.set_title("Errors cost more outside the target range", loc="left")
ax.margins(x=0.01)
fig.tight_layout()
plt.show()
""")

md(r"""
### Figure 2 — why the shape term targets lag

Two forecasts of the same rising reference, constructed to have **identical pointwise
error**: the *lagging* forecast repeats the current value, and the *following* forecast
tracks the rise but sits a constant offset below it. The offset is solved for in code so
that both have the same mean squared error.

Under mean squared error the two are an **exact tie** - a pointwise loss genuinely
cannot tell them apart. The shape term breaks the tie in favour of the forecast that
reproduces the rise, which is the one that would raise the alarm in time.
""")

co(r"""
MEAN, STD = 150.0, 50.0
to_std = lambda v: (torch.tensor([v], dtype=torch.float32) - MEAN) / STD

last_value = 100.0
reference = np.array([120.0, 140.0, 160.0, 185.0])
lagging = np.full_like(reference, last_value)

# Solve for the constant offset that gives the following forecast exactly the
# same mean squared error as the lagging one.
offset = float(np.sqrt(np.mean((reference - lagging) ** 2)))
following = reference - offset

print(f"constant offset solved for: {offset:.1f} mg/dL")
print(f"pointwise MSE   lagging {np.mean((reference - lagging) ** 2):8.1f}"
      f"   following {np.mean((reference - following) ** 2):8.1f}\n")

for name, cfg in (
    ("MSE only", ClinicalLossConfig(risk_gamma=0.0, shape_lambda=0.0, use_huber=False)),
    ("MSE + shape", ClinicalLossConfig(risk_gamma=0.0, shape_lambda=1.0, use_huber=False)),
):
    loss = ClinicalMultiHorizonLoss(MEAN, STD, cfg)
    lag_loss = float(loss(to_std(list(lagging)), to_std(list(reference))))
    fol_loss = float(loss(to_std(list(following)), to_std(list(reference))))
    if abs(fol_loss - lag_loss) < 1e-6:
        verdict = "exact tie: cannot distinguish them"
    else:
        verdict = ("prefers the following forecast" if fol_loss < lag_loss
                   else "prefers the lagging forecast")
    print(f"{name:>12}:  lagging {lag_loss:.4f}   following {fol_loss:.4f}   -> {verdict}")

horizons_plot = [15, 30, 45, 60]
fig, ax = plt.subplots(figsize=(3.5, 2.6))
ax.axhspan(HYPER, 210, color="#f9b4b4", zorder=0, lw=0)
ax.plot([0] + horizons_plot, [last_value] + list(reference), color="#1f3fff", lw=2,
        marker="o", ms=4, label="reference", zorder=3)
ax.plot([0] + horizons_plot, [last_value] + list(following), color="#f47230", lw=1.8,
        marker="s", ms=4, ls="--", label="following", zorder=3)
ax.plot([0] + horizons_plot, [last_value] + list(lagging), color="black", lw=1.8,
        marker="^", ms=4, ls=":", label="lagging", zorder=3)
ax.set_xlabel("Minutes ahead")
ax.set_ylabel("Glucose (mg/dL)")
ax.set_title("Equal pointwise error, different shape", loc="left")
ax.set_xticks([0] + horizons_plot)
# Legend below the axes: the upper area is occupied by the hyperglycaemia band.
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28),
          ncol=3, handlelength=1.8, columnspacing=1.2)
ax.margins(0.04)
fig.tight_layout()
plt.show()
""")

md(r"""
### A note on the anchor

`last_observed` extends the shape term to the step from the current glucose value to the
first horizon. It is left out of the demonstration above because it would dominate it:
the following forecast jumps 57 mg/dL away from the current value at the first step, and
with the anchor the term penalises that jump heavily, correctly but distractingly.

In training the anchor is normally kept, because the step from the present to the first
horizon is where lag originates. It is a parameter of the call, so both settings can be
compared in the ablation.
""")

md(r"""
### Ablation configurations

These are the loss conditions for the ablation table. `plain_huber` and `plain_mse` are
the controls: with both terms off the objective is exactly the unweighted loss.
""")

co(r"""
import pandas as pd

pd.DataFrame([
    {"configuration": name,
     "risk_gamma": cfg.risk_gamma,
     "shape_lambda": cfg.shape_lambda,
     "loss": "Huber" if cfg.use_huber else "MSE"}
    for name, cfg in ABLATION_CONFIGS.items()
])
""")

md(r"""
## 4. Running the full experiments

These require the datasets and a GPU; they are **not** run in this notebook. OhioT1DM is
covered by a data use agreement and is never committed to this repository.

```bash
# 1. sanity checks (no data needed)
python -m pytest tests -v

# 2. OhioT1DM, all 12 patients, six horizons
python run_phase2_hybrid_all_patients.py \
    --data-root "$CGM_OHIO_DATA_ROOT" \
    --output-root output/phase3_six_horizons

# 3. baselines, now including TFT
python baseline_experiments.py --data-root "$CGM_OHIO_DATA_ROOT" \
    --horizons 15 30 45 60 90 120

# 4. loss ablation
#    for each configuration in ABLATION_CONFIGS, train the hybrid and record
#    RMSE, MAE, MARD and time lag per patient and horizon
```
""")

md(r"""
## 5. Results

**Empty until the runs finish.** Fill from the saved CSVs; do not type numbers by hand.

### 5.1 Benchmark comparison, OhioT1DM (12 patients, mean ± SD)

| Model | 15 | 30 | 45 | 60 | 90 | 120 |
|---|---|---|---|---|---|---|
| Persistence | | | | | | |
| LSTM | | | | | | |
| GRU | | | | | | |
| BiLSTM | | | | | | |
| TCN | | | | | | |
| Transformer | | | | | | |
| CRNN | | | | | | |
| GluNet | | | | | | |
| **TFT** | | | | | | |
| **Adaptive hybrid** | | | | | | |

### 5.2 Loss ablation (hybrid, RMSE)

| Loss configuration | 15 | 30 | 45 | 60 | 90 | 120 | Time lag @60 |
|---|---|---|---|---|---|---|---|
| plain_mse (control) | | | | | | | |
| plain_huber | | | | | | | |
| no_risk_weight | | | | | | | |
| no_shape_term | | | | | | | |
| clinical_full | | | | | | | |

The claim to test is narrow: the shape term should reduce **time lag** and improve
hypoglycaemia detection. If it does not reduce RMSE as well, report that plainly.
""")

co(r"""
# Loader for the saved results. Run after the experiments; leaves the notebook
# usable before them.
import pandas as pd, pathlib

benchmark = pathlib.Path("output/benchmark/patientwise.csv")
if benchmark.exists():
    df = pd.read_csv(benchmark)
    summary = (df.groupby(["model", "horizon"])["RMSE"]
                 .agg(["mean", "std", "count"]).round(2).reset_index())
    print(f"{len(df)} patient-horizon rows")
    print("NOTE: these are the EARLIER five-horizon results already in the")
    print("repository, not the new six-horizon runs. 45 min is absent until")
    print("the experiments in section 4 are run.\n")
    display(summary.pivot(index="model", columns="horizon", values="mean"))
else:
    print("No benchmark results yet:", benchmark)
    print("Run the commands in section 4 first.")
""")

md(r"""
## 6. Reproducibility and limitations

**Verified in this environment**

* All 81 tests pass (`python -m pytest tests -q`), up from 50 collected before the CI fix.
* New tests cover: the canonical horizon list and its exactness on both sampling grids;
  that no runner still hard-codes the five-horizon list; TFT output shape, gradient flow,
  decoder causality, and that no input other than the circadian pair at the last step can
  change the known-future covariate; the loss reducing exactly to plain MSE in the control
  configuration, masking of missing targets, and the shape term separating a lagging from
  a following forecast.

**Not verified**

* No model in this notebook has been trained on patient data. Every behaviour shown
  uses synthetic tensors and demonstrates mechanics, not accuracy.
* The TFT baseline has never been trained on OhioT1DM. Its hyperparameters
  (`d_model=64`, 4 heads) are defaults, not tuned, and should be tuned on the validation
  split before it is reported as a competitor.
* The clinical loss has never been trained with. Whether the shape term reduces time lag
  in practice is an open question that section 5.2 is designed to answer.

**Carried over from the existing protocol**

* Sequences are built only inside continuous 5-minute segments; no interpolation, and
  target glucose is never imputed (`phase2_sequence_utils.py`).
* OhioT1DM is under a data use agreement; `.gitignore` excludes the data directory.
* ShanghaiT1DM has no wearable channels and no carbohydrate amounts, so only the common
  feature configuration applies there.
""")

nb["cells"] = C
nb.metadata.update({
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
})
nbf.write(nb, "/home/claude/cgm-forecasting-research/Phase3_Protocol_Extensions.ipynb")
print("written:", len(C), "cells")
