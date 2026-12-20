"""Tests for the reporting and statistics modules."""

import numpy as np
import pandas as pd
import pytest

from research_report import (
    _parse_horizon,
    comparative_table,
    coverage,
    load_results,
    patientwise_table,
    to_latex,
)
from research_stats import (
    bootstrap_ci,
    friedman_ranks,
    holm_correction,
    paired_against_reference,
    rank_biserial,
)


def frame(models=("A", "B"), horizons=(30, 60), patients=range(12), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for model in models:
        offset = 0.0 if model == "A" else 3.0
        for horizon in horizons:
            for patient in patients:
                rows.append({
                    "dataset": "D", "feature_config": "unspecified",
                    "model": model, "patient": patient, "horizon": float(horizon),
                    "RMSE": 20 + horizon / 4 + offset + rng.normal(0, 1),
                    "MAE": 15 + horizon / 5 + offset,
                    "MARD": 10 + horizon / 10,
                    "TimeLag_min": horizon * 0.8,
                    "CEG_A": 90.0, "CEG_B": 8.0, "CEG_C": 1.0,
                    "CEG_D": 0.5, "CEG_E": 0.5,
                })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- parsing
@pytest.mark.parametrize("raw,expected", [
    (30, 30.0), ("30", 30.0), ("30min", 30.0), ("30 min", 30.0), ("120min", 120.0),
])
def test_horizon_formats_are_accepted(raw, expected):
    assert _parse_horizon(raw) == expected


def test_unparseable_horizon_is_nan_not_a_guess():
    assert np.isnan(_parse_horizon("soon"))


# ----------------------------------------------------------------- tables
def test_patientwise_table_has_one_row_per_patient_plus_summary():
    table = patientwise_table(frame(), "D", "A", 60.0)
    assert len(table) == 13                      # 12 patients + Mean +/- SD
    assert table.iloc[-1]["Patient"] == "Mean +/- SD"


def test_summary_row_matches_the_patient_values():
    df = frame()
    table = patientwise_table(df, "D", "A", 60.0)
    values = df[(df.model == "A") & (df.horizon == 60.0)]["RMSE"]
    expected = f"{values.mean():.2f} +/- {values.std(ddof=1):.2f}"
    assert table.iloc[-1]["RMSE"] == expected


def test_patientwise_table_splits_by_feature_configuration():
    common = frame(models=("A",))
    common["feature_config"] = "common"
    multimodal = frame(models=("A",), seed=1)
    multimodal["feature_config"] = "multimodal"
    table = patientwise_table(pd.concat([common, multimodal]), "D", "A", 60.0)
    for config in ("common", "multimodal"):
        for metric in ("RMSE", "MAE", "MARD", "TimeLag_min"):
            assert f"{config} {metric}" in table.columns


def test_missing_combination_returns_none_rather_than_an_empty_table():
    assert patientwise_table(frame(), "D", "A", 999.0) is None
    assert patientwise_table(frame(), "nope", "A", 60.0) is None


def test_comparative_table_covers_every_model_and_horizon():
    table = comparative_table(frame(), "D")
    assert set(table.Model) == {"A", "B"}
    assert "30 min" in table.columns and "60 min" in table.columns


def test_absent_cell_is_marked_not_imputed():
    df = frame()
    df = df[~((df.model == "B") & (df.horizon == 30.0))]
    table = comparative_table(df, "D")
    assert table.loc[table.Model == "B", "30 min"].iloc[0] == "--"


def test_coverage_names_the_missing_horizons():
    row = coverage(frame(horizons=(30, 60))).iloc[0]
    assert "45" in row.horizons_missing
    assert "15" in row.horizons_missing
    assert row.patients == 12


def test_latex_escapes_the_plus_minus():
    tex = to_latex(patientwise_table(frame(), "D", "A", 60.0), "cap", "lab")
    assert "$\\pm$" in tex and "+/-" not in tex
    assert "\\begin{tabular}" in tex and "\\end{table}" in tex


def test_load_results_rejects_an_unknown_root(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_results(tmp_path)


# ----------------------------------------------------------------- statistics
def test_holm_is_monotone_and_at_least_the_raw_value():
    raw = [0.001, 0.02, 0.5]
    adjusted = holm_correction(raw)
    assert all(a >= r for a, r in zip(adjusted, raw))
    assert list(adjusted) == sorted(adjusted)


def test_holm_handles_an_empty_family():
    assert len(holm_correction([])) == 0


def test_rank_biserial_sign_follows_the_better_model():
    better, worse = np.arange(10.0), np.arange(10.0) + 2
    assert rank_biserial(better, worse) < 0
    assert rank_biserial(worse, better) > 0
    assert rank_biserial(better, better) == 0.0


def test_bootstrap_interval_brackets_the_mean():
    values = np.random.default_rng(0).normal(-2.0, 1.0, 30)
    low, high = bootstrap_ci(values)
    assert low < values.mean() < high
    assert high < 0                       # a real effect excludes zero


def test_bootstrap_needs_at_least_two_values():
    assert np.isnan(bootstrap_ci([1.0])[0])


def test_paired_test_detects_a_consistent_difference():
    stats = paired_against_reference(frame(), "A")
    row = stats[stats.horizon == 60].iloc[0]
    assert row.model == "B"
    assert row["mean_diff_RMSE"] < 0           # A is better
    assert row.ci95_high < 0
    assert row["significant_0.05"]
    assert row.n_patients == 12


def test_paired_test_uses_only_patients_present_in_both_models():
    df = frame()
    df = df[~((df.model == "B") & (df.patient.isin([0, 1, 2])))]
    stats = paired_against_reference(df, "A")
    assert stats[stats.horizon == 60].iloc[0].n_patients == 9


def test_unknown_reference_model_returns_none():
    assert paired_against_reference(frame(), "ghost") is None


def test_friedman_ranks_order_the_models_correctly():
    ranks = friedman_ranks(frame(models=("A", "B", "C")))
    at60 = ranks[ranks.horizon == 60].set_index("model").average_rank
    assert at60["A"] < at60["B"]
    assert (ranks.nemenyi_critical_difference > 0).all()


def test_friedman_needs_three_models():
    assert friedman_ranks(frame(models=("A", "B"))) is None
