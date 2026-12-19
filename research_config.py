"""
Canonical experimental protocol constants.

Single source of truth for the forecasting horizons so that every runner,
ablation and report uses the same set. Before this module the horizon list
was repeated as a literal in ~17 files, which is how the 45-minute horizon
required by the research plan came to be missing from all of them.

Usage
-----
    from research_config import HORIZONS_MIN, horizon_steps

    parser.add_argument("--horizons", type=int, nargs="+",
                        default=list(HORIZONS_MIN))
    steps = horizon_steps(step_min=5)      # [3, 6, 9, 12, 18, 24]
"""

from __future__ import annotations

from typing import Sequence

# Forecasting horizons in minutes, as specified in the research plan.
HORIZONS_MIN: tuple[int, ...] = (15, 30, 45, 60, 90, 120)

# The horizon set used before 45 minutes was added. Kept so that checkpoints
# and result files produced by earlier runs can still be loaded, by passing
# horizons=LEGACY_HORIZONS_MIN explicitly to a model constructor.
LEGACY_HORIZONS_MIN: tuple[int, ...] = (15, 30, 60, 90, 120)

# Sampling interval of the OhioT1DM CGM grid, in minutes.
OHIO_STEP_MIN: int = 5

# Sampling interval of the ShanghaiT1DM CGM grid, in minutes.
SHANGHAI_STEP_MIN: int = 15

# Clinical glycaemic thresholds, mg/dL.
HYPO_THRESHOLD_MGDL: float = 70.0
HYPER_THRESHOLD_MGDL: float = 180.0


def horizon_steps(
    step_min: int = OHIO_STEP_MIN,
    horizons_min: Sequence[int] | None = None,
) -> list[int]:
    """
    Convert horizons in minutes to offsets in samples.

    Raises
    ------
    ValueError
        If a horizon is not an exact multiple of the sampling interval.
        A silently truncated horizon would shift every target, so this is
        treated as an error rather than rounded.
    """
    horizons_min = (
        HORIZONS_MIN
        if horizons_min is None
        else horizons_min
    )

    bad = [
        h
        for h in horizons_min
        if h % step_min != 0
    ]

    if bad:
        raise ValueError(
            f"Horizons {bad} are not multiples of the {step_min}-minute "
            "sampling interval."
        )

    return [
        int(h) // int(step_min)
        for h in horizons_min
    ]


def validate_horizons(horizons_min: Sequence[int]) -> tuple[int, ...]:
    """Check a user-supplied horizon list and return it sorted."""
    if not horizons_min:
        raise ValueError("At least one horizon is required.")

    if any(h <= 0 for h in horizons_min):
        raise ValueError("Horizons must be positive.")

    if len(set(horizons_min)) != len(horizons_min):
        raise ValueError("Duplicate horizons are not allowed.")

    return tuple(sorted(int(h) for h in horizons_min))
