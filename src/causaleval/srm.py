"""Multi-arm Sample Ratio Mismatch (SRM) diagnostic using exact Pearson chi-square goodness-of-fit."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from .stats_core import chi2_sf


@dataclass(frozen=True)
class SRMResult:
    """Structured result of a Sample Ratio Mismatch integrity check."""

    observed_counts: tuple[int, ...]
    expected_counts: tuple[float, ...]
    observed_ratios: tuple[float, ...]
    expected_ratios: tuple[float, ...]
    standardized_residuals: tuple[float, ...]
    total_units: int
    chi2_stat: float
    df: int
    p_value: float
    alpha: float
    srm_detected: bool


def check_srm(
    observed_counts: Sequence[int],
    expected_ratios: Sequence[float] | None = None,
    alpha: float = 0.001,
) -> SRMResult:
    """Test whether observed experiment assignment counts deviate from intended traffic split."""
    if len(observed_counts) < 2:
        raise ValueError("SRM check requires at least 2 experiment arms.")
    if any(c < 0 for c in observed_counts):
        raise ValueError("Observed counts must be non-negative.")

    total = sum(observed_counts)
    if total <= 0:
        raise ValueError("Total observed count must be strictly positive.")

    k = len(observed_counts)
    if expected_ratios is None:
        norm_ratios = tuple(1.0 / k for _ in range(k))
    else:
        if len(expected_ratios) != k:
            raise ValueError("expected_ratios length must match observed_counts length.")
        if any(r <= 0.0 for r in expected_ratios):
            raise ValueError("All expected ratios must be strictly positive.")
        s = sum(expected_ratios)
        norm_ratios = tuple(r / s for r in expected_ratios)

    expected = tuple(total * r for r in norm_ratios)
    obs_ratios = tuple(c / total for c in observed_counts)
    chi2 = sum(((o - e) ** 2) / e for o, e in zip(observed_counts, expected))
    residuals = tuple((o - e) / math.sqrt(e * (1.0 - r)) for o, e, r in zip(observed_counts, expected, norm_ratios))
    df = k - 1
    p_val = chi2_sf(chi2, df)

    return SRMResult(
        observed_counts=tuple(int(c) for c in observed_counts),
        expected_counts=expected,
        observed_ratios=obs_ratios,
        expected_ratios=norm_ratios,
        standardized_residuals=residuals,
        total_units=total,
        chi2_stat=chi2,
        df=df,
        p_value=p_val,
        alpha=alpha,
        srm_detected=p_val < alpha,
    )
