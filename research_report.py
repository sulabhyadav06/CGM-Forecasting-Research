"""
Build every table and statistic the research plan asks for, from saved
per-patient metrics.

The study's runners each write their own CSV with their own column names. This
module normalises them into one frame and emits, for each dataset:

  * a patient-wise table per model per horizon, in the format the plan
    specifies: RMSE, MAE, MARD and time lag for each feature configuration,
    followed by Mean +/- SD over patients;
  * a comparative table of every model at every horizon;
  * paired statistics against a reference model, with multiple-comparison
    correction, effect sizes and confidence intervals.

Nothing here trains anything or invents a number: it only reads result files.
A metric that was never computed stays absent rather than being filled in.

    python research_report.py --out report/generated
"""

from __future__ import annotations

import argparse
import pathlib
from typing import Iterable

import numpy as np
import pandas as pd

from research_config import HORIZONS_MIN

# Canonical column names used inside this module.
CANON = ["dataset", "feature_config", "model", "patient", "horizon",
         "RMSE", "MAE", "MARD", "TimeLag_min",
         "CEG_A", "CEG_B", "CEG_C", "CEG_D", "CEG_E"]

METRICS = ["RMSE", "MAE", "MARD", "TimeLag_min"]

# How each known result file maps onto the canonical names.
SOURCES = [
    {
        "path": "output/benchmark/patientwise.csv",
        "dataset": "OhioT1DM",
        "rename": {"model": "model", "patient": "patient", "horizon": "horizon",
                   "RMSE": "RMSE", "MAE": "MAE", "MARD": "MARD",
                   "lag_min": "TimeLag_min",
                   "CEG_A": "CEG_A", "CEG_B": "CEG_B", "CEG_C": "CEG_C",
                   "CEG_D": "CEG_D", "CEG_E": "CEG_E"},
    },
    {
        "path": "output/shanghai_t1dm_architecture_results.csv",
        "dataset": "ShanghaiT1DM",
        "rename": {"Architecture": "model", "Patient": "patient", "Horizon": "horizon",
                   "RMSE": "RMSE", "MAE": "MAE", "MARD": "MARD",
                   "TimeLag_min": "TimeLag_min",
                   "CEGA_A_%": "CEG_A", "CEGA_B_%": "CEG_B", "CEGA_C_%": "CEG_C",
                   "CEGA_D_%": "CEG_D", "CEGA_E_%": "CEG_E"},
    },
]


def _parse_horizon(value) -> float:
    """Accept 30, '30', '30min' and '30 min'."""
    if pd.isna(value):
        return np.nan
    text = str(value).lower().replace("min", "").replace(" ", "")
    try:
        return float(text)
    except ValueError:
        return np.nan


def load_results(root: str | pathlib.Path = ".") -> pd.DataFrame:
    """Read every known result file that exists and return one tidy frame."""
    root = pathlib.Path(root)
    frames = []
    for source in SOURCES:
        path = root / source["path"]
        if not path.exists():
            continue
        raw = pd.read_csv(path)
        missing = [c for c in source["rename"] if c not in raw.columns]
        if missing:
            raise ValueError(f"{path}: expected columns absent: {missing}")
        df = raw.rename(columns=source["rename"])[list(source["rename"].values())]
        df["dataset"] = source["dataset"]
        if "feature_config" not in df.columns:
            # These runs did not record a feature configuration.
            df["feature_config"] = "unspecified"
        df["horizon"] = df["horizon"].map(_parse_horizon)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no result files found under {root}")
    out = pd.concat(frames, ignore_index=True)
    for column in CANON:
        if column not in out.columns:
            out[column] = np.nan
    return out[CANON]


def coverage(df: pd.DataFrame) -> pd.DataFrame:
    """What has actually been run, so gaps are visible rather than implied."""
    rows = []
    for dataset, block in df.groupby("dataset"):
        present = sorted(int(h) for h in block.horizon.dropna().unique())
        rows.append({
            "dataset": dataset,
            "patients": block.patient.nunique(),
            "models": block.model.nunique(),
            "horizons_present": ", ".join(str(h) for h in present),
            "horizons_missing": ", ".join(
                str(h) for h in HORIZONS_MIN if h not in present) or "none",
        })
    return pd.DataFrame(rows)


def _fmt(mean: float, sd: float, digits: int = 2) -> str:
    if np.isnan(mean):
        return "--"
    if np.isnan(sd):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} +/- {sd:.{digits}f}"


def patientwise_table(df: pd.DataFrame, dataset: str, model: str,
                      horizon: float) -> pd.DataFrame | None:
    """One row per patient, one block of metrics per feature configuration."""
    block = df[(df.dataset == dataset) & (df.model == model)
               & (df.horizon == horizon)]
    if block.empty:
        return None

    configs = sorted(block.feature_config.unique())
    patients = sorted(block.patient.unique(), key=str)

    rows = []
    for patient in patients:
        row: dict[str, object] = {"Patient": patient}
        for config in configs:
            cell = block[(block.patient == patient) & (block.feature_config == config)]
            for metric in METRICS:
                label = metric if len(configs) == 1 else f"{config} {metric}"
                row[label] = float(cell[metric].iloc[0]) if len(cell) else np.nan
        rows.append(row)

    table = pd.DataFrame(rows)
    summary: dict[str, object] = {"Patient": "Mean +/- SD"}
    for column in table.columns[1:]:
        summary[column] = _fmt(table[column].mean(), table[column].std(ddof=1))
    numeric = table.round(2).astype(object)
    return pd.concat([numeric, pd.DataFrame([summary])], ignore_index=True)


def comparative_table(df: pd.DataFrame, dataset: str,
                      metric: str = "RMSE") -> pd.DataFrame | None:
    """Models down the side, horizons across the top, Mean +/- SD in each cell."""
    block = df[df.dataset == dataset]
    if block.empty:
        return None
    horizons = sorted(block.horizon.dropna().unique())
    rows = []
    for model in sorted(block.model.unique()):
        row: dict[str, object] = {"Model": model}
        for horizon in horizons:
            cell = block[(block.model == model) & (block.horizon == horizon)][metric]
            row[f"{int(horizon)} min"] = (
                _fmt(cell.mean(), cell.std(ddof=1)) if len(cell) else "--")
        rows.append(row)
    return pd.DataFrame(rows)


def to_latex(table: pd.DataFrame, caption: str, label: str) -> str:
    body = " \\\\\n".join(
        " & ".join(str(v).replace("+/-", "$\\pm$") for v in row)
        for row in table.itertuples(index=False))
    header = " & ".join(str(c).replace("_", " ") for c in table.columns)
    return (
        "\\begin{table}[!t]\n\\centering\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\footnotesize\n"
        f"\\begin{{tabular}}{{l{'c' * (len(table.columns) - 1)}}}\n\\toprule\n"
        f"{header} \\\\\n\\midrule\n{body} \\\\\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def build(root: str = ".", out: str = "report/generated",
          reference_model: str | None = None) -> dict[str, int]:
    from research_stats import paired_against_reference, friedman_ranks

    root_path, out_path = pathlib.Path(root), pathlib.Path(out)
    (out_path / "tables").mkdir(parents=True, exist_ok=True)

    df = load_results(root_path)
    df.to_csv(out_path / "all_results_normalised.csv", index=False)
    cov = coverage(df)
    cov.to_csv(out_path / "coverage.csv", index=False)
    print(cov.to_string(index=False), "\n")

    written = {"patientwise": 0, "comparative": 0, "stats": 0}
    sheets: dict[str, pd.DataFrame] = {"coverage": cov}

    for dataset in sorted(df.dataset.unique()):
        block = df[df.dataset == dataset]
        for model in sorted(block.model.unique()):
            for horizon in sorted(block.horizon.dropna().unique()):
                table = patientwise_table(df, dataset, model, horizon)
                if table is None:
                    continue
                stem = f"{dataset}_{model}_PH{int(horizon)}".replace(" ", "_")
                table.to_csv(out_path / "tables" / f"{stem}.csv", index=False)
                (out_path / "tables" / f"{stem}.tex").write_text(to_latex(
                    table,
                    f"Patient-wise results, {model} on {dataset}, "
                    f"PH = {int(horizon)} min.",
                    f"tab:pw_{stem}"))
                written["patientwise"] += 1
                if len(sheets) < 40:
                    sheets[stem[:31]] = table

        comparison = comparative_table(df, dataset)
        if comparison is not None:
            comparison.to_csv(out_path / "tables" / f"compare_{dataset}.csv", index=False)
            (out_path / "tables" / f"compare_{dataset}.tex").write_text(to_latex(
                comparison,
                f"RMSE (mg/dL, mean $\\pm$ SD over patients) on {dataset}.",
                f"tab:cmp_{dataset}"))
            sheets[f"compare_{dataset}"[:31]] = comparison
            written["comparative"] += 1

        if reference_model and reference_model in set(block.model):
            stats = paired_against_reference(block, reference_model)
            if stats is not None and len(stats):
                stats.to_csv(out_path / "tables" / f"stats_{dataset}.csv", index=False)
                sheets[f"stats_{dataset}"[:31]] = stats
                written["stats"] += 1
            ranks = friedman_ranks(block)
            if ranks is not None:
                ranks.to_csv(out_path / "tables" / f"friedman_{dataset}.csv", index=False)
                sheets[f"friedman_{dataset}"[:31]] = ranks

    with pd.ExcelWriter(out_path / "research_tables.xlsx", engine="openpyxl") as writer:
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=name[:31], index=False)

    print(f"patient-wise tables: {written['patientwise']}")
    print(f"comparative tables : {written['comparative']}")
    print(f"statistics tables  : {written['stats']}")
    print(f"written to         : {out_path}")
    return written


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--out", default="report/generated")
    parser.add_argument("--reference-model", default=None,
                        help="model to compare all others against, e.g. Persistence")
    args = parser.parse_args(list(argv) if argv is not None else None)
    build(args.root, args.out, args.reference_model)


if __name__ == "__main__":
    main()
