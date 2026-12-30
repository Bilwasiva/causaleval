"""Always-valid mixture Sequential Probability Ratio Test (mSPRT) and peeking-inflation simulation."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Sequence

from .stats_core import sample_mean_var, welch_ttest


@dataclass(frozen=True)
class MSPRTResult:
    """Always-valid sequential hypothesis test and confidence sequence snapshot."""

    n_control: int
    n_treatment: int
    lift_abs: float
    std_error: float
    tau_sq: float
    bayes_factor: float
    always_valid_p: float
    cs_low: float
    cs_high: float
    alpha: float
    significant: bool


def msprt_test(
    control: Sequence[float],
    treatment: Sequence[float],
    tau_sq: float | None = None,
    alpha: float = 0.05,
) -> MSPRTResult:
    """Compute Johari et al. always-valid normal mSPRT p-value and confidence sequence.

    Under H0: Delta = 0, the mixture likelihood ratio Lambda_n is a nonnegative supermartingale
    with E[Lambda_n] <= 1, guaranteeing P(exists t: p_av(t) <= alpha) <= alpha under arbitrary peeking.
    """
    nc = len(control)
    nt = len(treatment)
    if nc < 2 or nt < 2:
        raise ValueError("Both arms require at least 2 observations for mSPRT.")

    mc, vc = sample_mean_var(control)
    mt, vt = sample_mean_var(treatment)
    diff = mt - mc
    v_n = vc / nc + vt / nt
    se = math.sqrt(v_n)

    # Default mixing variance calibrated to a moderate standardized effect prior (~0.05 * pooled_var).
    if tau_sq is None:
        pooled_var = max(0.5 * (vc + vt), 1e-9)
        tau_sq = 0.04 * pooled_var
    if tau_sq <= 0.0:
        raise ValueError("tau_sq must be strictly positive.")

    if v_n <= 1e-18:
        bf = 1.0 if diff == 0.0 else float("inf")
        av_p = 1.0 if diff == 0.0 else 0.0
        half_width = 0.0
    else:
        ratio = v_n / (v_n + tau_sq)
        log_bf = 0.5 * math.log(ratio) + (tau_sq * diff * diff) / (2.0 * v_n * (v_n + tau_sq))
        bf = math.exp(min(log_bf, 700.0))
        av_p = min(1.0, 1.0 / bf) if bf > 0.0 else 1.0

        inner = 2.0 * math.log(1.0 / alpha) - math.log(ratio)
        half_width = math.sqrt(max(0.0, (v_n * (v_n + tau_sq) / tau_sq) * inner))

    return MSPRTResult(
        n_control=nc,
        n_treatment=nt,
        lift_abs=diff,
        std_error=se,
        tau_sq=tau_sq,
        bayes_factor=bf,
        always_valid_p=av_p,
        cs_low=diff - half_width,
        cs_high=diff + half_width,
        alpha=alpha,
        significant=av_p <= alpha,
    )


@dataclass(frozen=True)
class PeekingSimulationResult:
    """Empirical comparison of Type-I error under repeated interim peeking: naive t-test vs always-valid mSPRT."""

    n_trials: int
    checkpoints: tuple[int, ...]
    alpha: float
    naive_false_positive_rate: float
    msprt_false_positive_rate: float
    inflation_factor: float


def simulate_peeking_vs_msprt(
    n_trials: int = 300,
    checkpoints: Sequence[int] = (50, 100, 200, 400, 800, 1200),
    alpha: float = 0.05,
    tau_sq: float = 0.04,
    seed: int = 2026,
) -> PeekingSimulationResult:
    """Simulate sharp-null (Delta = 0) experiments with repeated peeking across checkpoints."""
    rng = random.Random(seed)
    sorted_pts = tuple(sorted(checkpoints))
    max_n = sorted_pts[-1]
    naive_rejects = 0
    msprt_rejects = 0

    for _ in range(n_trials):
        c_stream = [rng.gauss(0.0, 1.0) for _ in range(max_n)]
        t_stream = [rng.gauss(0.0, 1.0) for _ in range(max_n)]

        naive_hit = False
        msprt_hit = False
        for cp in sorted_pts:
            c_sub = c_stream[:cp]
            t_sub = t_stream[:cp]
            if not naive_hit and welch_ttest(c_sub, t_sub, alpha=alpha).significant:
                naive_hit = True
            if not msprt_hit and msprt_test(c_sub, t_sub, tau_sq=tau_sq, alpha=alpha).significant:
                msprt_hit = True
            if naive_hit and msprt_hit:
                break

        if naive_hit:
            naive_rejects += 1
        if msprt_hit:
            msprt_rejects += 1

    naive_fpr = naive_rejects / n_trials
    msprt_fpr = msprt_rejects / n_trials
    inflation = (naive_fpr / alpha) if alpha > 0.0 else 0.0

    return PeekingSimulationResult(
        n_trials=n_trials,
        checkpoints=sorted_pts,
        alpha=alpha,
        naive_false_positive_rate=naive_fpr,
        msprt_false_positive_rate=msprt_fpr,
        inflation_factor=inflation,
    )
