# Six-horizon benchmark

Per-patient CGM forecasting on OhioT1DM and ShanghaiT1DM at 15, 30, 45, 60, 90
and 120 minutes. One multi-horizon model per patient covers all six horizons.

This directory holds the code that produced the results reported in the paper.
**No patient data is stored in this repository.** OhioT1DM is under a Data Use
Agreement and must be obtained from its maintainers; ShanghaiT1DM is public.

## Data layout

Point the runner at your own copies:

```bash
export CGM_OHIO_FEATURES=/path/to/ohio_features   # {pid}_training.csv, {pid}_testing.csv
export CGM_SHANGHAI_DIR=/path/to/Shanghai_T1DM    # {pid}_*.xls / .xlsx
export CGM_RUNS_DIR=runs                          # where results are written
```

OhioT1DM feature CSVs are produced by the preprocessing scripts in the
repository root; the 2020 cohort's acceleration columns come from
`ohio2020_acceleration_preprocessing.py`.

## Running

```bash
# the full benchmark, one dataset and feature set at a time
python experiments/six_horizon/runner.py --dataset OhioT1DM   --config common
python experiments/six_horizon/runner.py --dataset OhioT1DM   --config multimodal
python experiments/six_horizon/runner.py --dataset ShanghaiT1DM --config common

# one model, one patient, for a quick check
python experiments/six_horizon/runner.py --dataset ShanghaiT1DM --config common \
    --models Hybrid+skip --patients 1001

# the clinical-loss ablation
for L in plain_mse shape_only risk_only clinical_full; do
  python experiments/six_horizon/runner.py --dataset OhioT1DM --config common \
      --models Hybrid+skip --loss "$L" --max-epochs 30 \
      --out-dir "runs/ablation_OhioT1DM_$L"
done
```

Each run writes `patientwise.csv` and per-patient `preds/*.npz` into its output
directory. `plots.py` turns those `.npz` files into the clinical panels and
Clarke error grids.

On two CPU cores with no GPU, OhioT1DM takes roughly 40 minutes per feature set
and ShanghaiT1DM about 5 minutes.

## The `+skip` suffix

Models whose name ends in `+skip` are wrapped in `WithGlucoseSkip`, which adds
the current glucose value to the network's output, so the network predicts the
**change** rather than the level:

```python
class WithGlucoseSkip(nn.Module):
    def forward(self, x):
        return x[:, -1:, 0] + self.inner(x)
```

CRNN and GluNet already predict the change, as their papers specify, so they are
not wrapped. This is not cosmetic. Without the skip the proposed hybrid scores
18.21 RMSE at 15 min on ShanghaiT1DM against 9.11 with it, and loses to
persistence. Both variants are kept in `ALL_MODELS` so the difference can be
reproduced. Comparisons in the paper use the `+skip` set throughout, so that
what is being compared is architecture rather than output parameterisation.

## What the results show

The honest summary, with the numbers in `REPORT.md`:

- Of 162 paired comparisons of the hybrid against the benchmarks, 13 survive
  Holm correction. Twelve are against persistence; the thirteenth is against
  TFT+skip at 15 min by 0.41 mg/dL.
- Nine architectures are statistically indistinguishable from one another.
- The trajectory-shape loss term gives a small consistent gain (19 of 24
  patients, mean 0.58 mg/dL, Wilcoxon p = 0.018); Kovatchev risk weighting
  costs more than it gives.
- The shape term does **not** reduce prediction lag, which is what it was added
  to do. Every model still lags 69–90 minutes at a 120-minute horizon.

Single seed, no hyperparameter tuning beyond early stopping, TFT at defaults.
