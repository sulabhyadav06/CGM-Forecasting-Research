"""
Paired statistical comparison of forecasting models, at patient level.

With 12 patients the sample is small and not plausibly normal, so the tests are
non-parametric. Three things are reported together, because a p-value alone
says nothing about how much better a model is:

  * the mean paired difference with a bootstrap 95% confidence interval;
  * the Wilcoxon signed-rank p-value, Holm-corrected across the models
    compared in the same family;
  * the matched-pairs rank-biserial correlation as an effect size.

Across all models at once, a Friedman test with average ranks and the Nemenyi
critical difference says whether any model differs from the rest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# Nemenyi critical values at alpha = 0.05, indexed by number of models
# (Demsar, JMLR 7:1-30, 2006).
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
               8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268,
               13: 3.313, 14: 3.354, 15: 3.391}


def holm_correction(p_values) -> np.ndarray:
    """Holm-Bonferroni step-down adjustment, monotone and capped at 1."""
    p = np.asarray(list(p_values), dtype=float)
    if p.size == 0:
        return p
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (p.size - rank) * p[index]))
        adjusted[index] = running
    return adjusted


def rank_biserial(a, b) -> float:
    """Matched-pairs effect size in [-1, 1]; negative favours `a`."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[~np.isnan(d) & (d != 0)]
    if d.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())


def bootstrap_ci(values, n_boot: int = 10000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean, resampling patients."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if v.size < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, (n_boot, v.size))].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)),
            float(np.quantile(means, 1 - alpha / 2)))


def paired_against_reference(df: pd.DataFrame, reference_model: str,
                             metric: str = "RMSE") -> pd.DataFrame | None:
    """
    Compare every model with `reference_model`, patient by patient, per horizon.

    Only patients evaluated under both models enter a comparison, so the pairing
    is genuine. A negative difference means the reference is better.
    """
    if reference_model not in set(df.model):
        return None

    rows = []
    for horizon, block in df.groupby("horizon"):
        wide = block.pivot_table(index="patient", columns="model",
                                 values=metric, aggfunc="mean")
        if reference_model not in wide.columns:
            continue
        others = [m for m in wide.columns if m != reference_model]
        raw_p = []
        staged = []
        for model in others:
            pair = wide[[reference_model, model]].dropna()
            if len(pair) < 3:
                continue
            ref_values = pair[reference_model].to_numpy()
            other_values = pair[model].to_numpy()
            difference = ref_values - other_values
            try:
                p_value = stats.wilcoxon(ref_values, other_values).pvalue
            except ValueError:          # all differences zero
                p_value = 1.0
            low, high = bootstrap_ci(difference)
            staged.append({
                "horizon": int(horizon),
                "reference": reference_model,
                "model": model,
                "n_patients": int(len(pair)),
                f"mean_diff_{metric}": float(np.mean(difference)),
                "ci95_low": low,
                "ci95_high": high,
                "reference_better_in": int((difference < 0).sum()),
                "rank_biserial": rank_biserial(ref_values, other_values),
                "p_raw": float(p_value),
            })
            raw_p.append(p_value)
        for row, adjusted in zip(staged, holm_correction(raw_p)):
            row["p_holm"] = float(adjusted)
            row["significant_0.05"] = bool(adjusted < 0.05)
            rows.append(row)

    return pd.DataFrame(rows) if rows else None


def friedman_ranks(df: pd.DataFrame, metric: str = "RMSE") -> pd.DataFrame | None:
    """Average rank of every model per horizon, with the Nemenyi threshold."""
    rows = []
    for horizon, block in df.groupby("horizon"):
        wide = block.pivot_table(index="patient", columns="model",
                                 values=metric, aggfunc="mean").dropna()
        n_patients, n_models = wide.shape
        if n_models < 3 or n_patients < 3:
            continue
        ranks = np.apply_along_axis(stats.rankdata, 1, wide.to_numpy()).mean(axis=0)
        p_value = stats.friedmanchisquare(*wide.to_numpy().T).pvalue
        critical = NEMENYI_Q05.get(n_models, np.nan) * np.sqrt(
            n_models * (n_models + 1) / (6 * n_patients))
        for model, rank in zip(wide.columns, ranks):
            rows.append({
                "horizon": int(horizon),
                "model": model,
                "average_rank": float(rank),
                "n_patients": int(n_patients),
                "friedman_p": float(p_value),
                "nemenyi_critical_difference": float(critical),
            })
    return pd.DataFrame(rows) if rows else None
