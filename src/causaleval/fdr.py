"""Multiple-hypothesis testing corrections for guardrail & scorecard experiments: BH-FDR, Holm-Bonferroni, Bonferroni."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class MultipleTestingResult:
    """Adjusted p-values/q-values and rejection mask across M simultaneous hypotheses."""

    method: str
    alpha: float
    raw_p_values: tuple[float, ...]
    adjusted_p_values: tuple[float, ...]
    rejected: tuple[bool, ...]
    num_rejected: int


def _validate_pvalues(p_values: Sequence[float]) -> list[float]:
    if not p_values:
        raise ValueError("p_values must be non-empty.")
    out: list[float] = []
    for p in p_values:
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"p-value must lie in [0, 1], got {p}.")
        out.append(float(p))
    return out


def bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> MultipleTestingResult:
    ps = _validate_pvalues(p_values)
    m = len(ps)
    adj = tuple(min(1.0, p * m) for p in ps)
    rej = tuple(q <= alpha for q in adj)
    return MultipleTestingResult("bonferroni", alpha, tuple(ps), adj, rej, sum(rej))


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> MultipleTestingResult:
    """Step-down Holm-Bonferroni procedure controlling Family-Wise Error Rate (FWER)."""
    ps = _validate_pvalues(p_values)
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, ps[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    rej = tuple(q <= alpha for q in adj)
    return MultipleTestingResult("holm_bonferroni", alpha, tuple(ps), tuple(adj), rej, sum(rej))


def benjamini_hochberg(p_values: Sequence[float], alpha: float = 0.05) -> MultipleTestingResult:
    """Step-up Benjamini-Hochberg procedure controlling False Discovery Rate (FDR)."""
    ps = _validate_pvalues(p_values)
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    running_min = 1.0
    for rev_rank in range(m - 1, -1, -1):
        idx = order[rev_rank]
        val = min(1.0, ps[idx] * m / (rev_rank + 1))
        running_min = min(running_min, val)
        adj[idx] = running_min
    rej = tuple(q <= alpha for q in adj)
    return MultipleTestingResult("benjamini_hochberg", alpha, tuple(ps), tuple(adj), rej, sum(rej))
