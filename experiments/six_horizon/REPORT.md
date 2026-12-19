# Six-horizon benchmark: OhioT1DM and ShanghaiT1DM

All numbers below were computed in this analysis from the raw datasets. No value is carried over from earlier runs or from the literature.

## What was run

| dataset      | feature_config   |   patients |   models |   horizons |   rows |
|:-------------|:-----------------|-----------:|---------:|-----------:|-------:|
| OhioT1DM     | common           |         12 |       10 |          6 |    720 |
| OhioT1DM     | multimodal       |         12 |       10 |          6 |    720 |
| ShanghaiT1DM | common           |         12 |       17 |          6 |   1224 |

Horizons: 15, 30, 45, 60, 90 and 120 min. Per-patient training, one multi-horizon model per patient covering all six horizons, chronological train/validation split, early stopping on validation RMSE, one seed.

## The output-parameterisation problem

The first ShanghaiT1DM run put the proposed hybrid **last of ten models**. The cause was not the architecture. `HorizonAwareResidualHybrid` is residual around its GRU branch but has no skip to the current glucose value, whereas CRNN and GluNet both predict the *change* from current glucose, as their papers specify. Models without the skip were worse than persistence; models with it were better.

| model       |   RMSE at 15 min (mg/dL) |
|:------------|-------------------------:|
| Hybrid      |                    18.21 |
| Hybrid+skip |                     9.11 |
| Persistence |                     9.33 |

Every level-predicting model was therefore re-run with the same skip, so the comparison is of architectures rather than of output parameterisation. All OhioT1DM results use the skip throughout.

## Headline result

### OhioT1DM, multimodal features, RMSE (mg/dL, mean over 12 patients)

| model            |    15 |    30 |    45 |    60 |    90 |   120 |
|:-----------------|------:|------:|------:|------:|------:|------:|
| TCN+skip         | 11.84 | 19.94 | 26.7  | 32.71 | 41.85 | 48.72 |
| GluNet           | 12.05 | 20.31 | 27.1  | 32.73 | 41.65 | 48.09 |
| Hybrid+skip      | 12.2  | 20.42 | 26.96 | 32.75 | 41.51 | 47.91 |
| TFT+skip         | 12.29 | 20.45 | 27.28 | 32.98 | 42.03 | 48.55 |
| GRU+skip         | 12.15 | 20.58 | 27.46 | 33.32 | 42.25 | 48.2  |
| Transformer+skip | 12.58 | 20.82 | 27.76 | 33.35 | 42.03 | 48.19 |
| LSTM+skip        | 12.36 | 20.89 | 27.72 | 33.38 | 41.88 | 47.96 |
| CRNN             | 12.51 | 21.11 | 27.98 | 33.45 | 42    | 48.38 |
| BiLSTM+skip      | 12.38 | 20.87 | 27.76 | 33.54 | 42.62 | 48.7  |
| Persistence      | 13.44 | 23.2  | 31.29 | 38.03 | 48.5  | 56.19 |

### Is the hybrid better than the benchmarks?

Of **162 paired comparisons** (hybrid against every other model, at every horizon, on both datasets and both feature configurations), **13** are significant after Holm correction. Twelve are the hybrid beating **persistence**. The thirteenth is against **TFT+skip** on OhioT1DM common features at 15 min, a margin of 0.41 mg/dL (95% CI [0.20, 0.63], p = 0.027) — statistically real, clinically negligible, and the single horizon at which the hybrid separates from any deep-learning benchmark.

Apart from that one cell, the hybrid is **not significantly better than any deep-learning benchmark at any horizon on either dataset**. The largest mean advantage over a benchmark is about 1 mg/dL, with a bootstrap confidence interval that includes zero.

## Clinical metrics

### Clarke error grid, zones A+B (%), OhioT1DM multimodal

| model            |   15 |   30 |   45 |   60 |   90 |   120 |
|:-----------------|-----:|-----:|-----:|-----:|-----:|------:|
| Hybrid+skip      | 99.6 | 98.6 | 97.6 | 96.9 | 95.2 |  93.6 |
| Persistence      | 99.7 | 99   | 97.9 | 96.8 | 94.4 |  92.2 |
| TFT+skip         | 99.5 | 98.6 | 97.7 | 96.8 | 95.2 |  93.6 |
| CRNN             | 99.6 | 98.7 | 97.7 | 96.7 | 95.2 |  93.9 |
| TCN+skip         | 99.6 | 98.5 | 97.5 | 96.7 | 95.1 |  93.7 |
| GRU+skip         | 99.6 | 98.8 | 97.7 | 96.7 | 94.9 |  93.6 |
| BiLSTM+skip      | 99.6 | 98.6 | 97.5 | 96.6 | 95   |  93.6 |
| GluNet           | 99.6 | 98.6 | 97.6 | 96.6 | 95.1 |  93.6 |
| LSTM+skip        | 99.5 | 98.3 | 97.2 | 96.3 | 94.9 |  93.6 |
| Transformer+skip | 99.4 | 98.5 | 97.3 | 96.3 | 94.9 |  93.7 |

Persistence has the highest A+B share at 15-60 min. By error-grid criteria the deep models separate from doing nothing only at 90 and 120 min.

### Prediction time lag (min), OhioT1DM multimodal

| model            |   15 |   30 |   45 |   60 |   90 |   120 |
|:-----------------|-----:|-----:|-----:|-----:|-----:|------:|
| TCN+skip         |  8.8 | 17.9 | 27.9 | 37.1 | 55   |  69.2 |
| BiLSTM+skip      | 10   | 20.4 | 30   | 40   | 58.3 |  75.4 |
| Transformer+skip |  9.6 | 20.4 | 30   | 40   | 59.6 |  77.9 |
| GRU+skip         |  9.6 | 19.6 | 29.6 | 39.2 | 59.6 |  78.3 |
| CRNN             | 10.4 | 22.5 | 32.5 | 42.9 | 62.1 |  80.4 |
| TFT+skip         | 10   | 20.4 | 30.8 | 42.1 | 60.4 |  80.8 |
| Hybrid+skip      | 10.4 | 19.6 | 30.8 | 40.4 | 60   |  82.1 |
| GluNet           | 10.4 | 21.2 | 31.7 | 42.1 | 63.3 |  87.5 |
| LSTM+skip        | 10.4 | 22.9 | 33.3 | 44.6 | 67.1 |  89.6 |
| Persistence      | 12.5 | 27.5 | 42.9 | 57.9 | 87.1 | 117.5 |

Every model still lags substantially. TCN+skip has the lowest lag at every horizon (69 min at a 120-min horizon, against 118 for persistence); the hybrid is mid-pack at 82 min.

## Figures

![OhioT1DM: hybrid forecasts over six horizons, for the windows richest in hypoglycaemia, hyperglycaemia and rapid change. The predicted trace visibly trails the reference as the horizon grows.](figures/clinical_OhioT1DM_Hybrid_skip.png)

OhioT1DM: hybrid forecasts over six horizons, for the windows richest in hypoglycaemia, hyperglycaemia and rapid change. The predicted trace visibly trails the reference as the horizon grows.

![ShanghaiT1DM: the same three scenarios at 15-min sampling.](figures/clinical_ShanghaiT1DM_Hybrid_skip.png)

ShanghaiT1DM: the same three scenarios at 15-min sampling.

![Clarke error grid for the hybrid on OhioT1DM, all 12 patients pooled, one panel per horizon.](figures/clarke_OhioT1DM_Hybrid_skip.png)

Clarke error grid for the hybrid on OhioT1DM, all 12 patients pooled, one panel per horizon.


## Loss ablation

Four loss configurations, the same Hybrid+skip architecture, 12 patients per dataset, OhioT1DM common features and ShanghaiT1DM: plain MSE, a trajectory-shape term alone, Kovatchev risk weighting alone, and both together.

### Mean RMSE (mg/dL)

|                                   |    15 |    30 |    45 |    60 |    90 |   120 |
|:----------------------------------|------:|------:|------:|------:|------:|------:|
| ('OhioT1DM', 'clinical_full')     | 12.07 | 20.45 | 27.34 | 33.5  | 43.09 | 49.74 |
| ('OhioT1DM', 'plain_mse')         | 12.05 | 20.42 | 27.21 | 33.26 | 42.21 | 48.35 |
| ('OhioT1DM', 'risk_only')         | 12.24 | 20.66 | 27.59 | 33.86 | 43.59 | 50.38 |
| ('OhioT1DM', 'shape_only')        | 11.77 | 19.98 | 26.79 | 32.55 | 41.54 | 47.57 |
| ('ShanghaiT1DM', 'clinical_full') |  8.67 | 16.82 | 23.26 | 29.58 | 39.63 | 47.35 |
| ('ShanghaiT1DM', 'plain_mse')     |  9.11 | 16.15 | 22.48 | 28.17 | 36.75 | 43.11 |
| ('ShanghaiT1DM', 'risk_only')     |  8.93 | 16.36 | 23.62 | 29.2  | 38.74 | 46.08 |
| ('ShanghaiT1DM', 'shape_only')    |  8.41 | 15.99 | 21.92 | 27.32 | 35.96 | 42.47 |

### The shape term helps; the risk weighting hurts

The trajectory-shape term lowers RMSE in **all 12 dataset-horizon cells**. Taking each patient as one unit (the mean difference over their six horizons, so horizons are not counted as independent), it is better for **19 of 24 patients**, by a mean of **0.58 mg/dL** (95% CI [0.13, 1.04], Wilcoxon p = 0.018, sign test p = 0.0066). Split by dataset: OhioT1DM 10/12, p = 0.027; ShanghaiT1DM 9/12, p = 0.20.

No single horizon survives Holm correction across the 36-test ablation family (smallest adjusted p = 0.29), so the evidence is the consistent direction and the patient-level test, not any one cell.

Kovatchev risk weighting is **worse in 11 of 12 cells**, and the penalty grows with horizon (ShanghaiT1DM: +2.97 mg/dL at 120 min). Combining both terms is worse than the shape term alone, because the risk weighting cancels its gain.

### The shape term does not reduce prediction lag

It was added to cut the lag, and it does not: the mean time-lag change over all cells is **+0.62 min**. It improves accuracy by some other route, not by making the model anticipate turns earlier. Prediction lag remains unsolved.

## Limitations

- **One seed per model.** Differences of about 1 mg/dL are within what seed variation could produce; the statistics above already treat them as unresolved.
- **No hyperparameter tuning** beyond early stopping. TFT in particular runs at defaults and is not a tuned competitor.
- **ShanghaiT1DM per-patient training sets are small** (113 test windows for patient 1001), so its numbers are noisy and flexible models are data-starved.
- **Persistence time lag recovers the horizon exactly on ShanghaiT1DM but comes back one 5-min step low on OhioT1DM**, because gaps in the Ohio test series break window contiguity. It affects all models equally.
- 2020-cohort wearable data is acceleration only (45-89% coverage, with an availability flag); heart rate and steps are empty for those six patients.
- ShanghaiT1DM meals are event indicators: the dataset records no carbohydrate amounts.
- The ablation ran on OhioT1DM **common** features only, one seed, and its patient-level test is a single pre-specified comparison; it should be repeated across seeds before the shape term is claimed as an established gain.
- Six of 2,664 rows carry a **negative time lag** (ShanghaiT1DM patients 1008, 1009 and 1010 at 15, 90 and 120 min, across five models), meaning the cross-correlation placed the prediction ahead of the reference. That is an artefact of short, gappy records rather than a real result; it inflates the lag SD on ShanghaiT1DM and those cells should not be read as anticipation.
- Retrospective evaluation only. Nothing here is clinical validation.
