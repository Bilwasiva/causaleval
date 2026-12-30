"""Off-Policy Evaluation (OPE) for contextual bandits & recommenders: IPS, Clipped IPS, SNIPS, DM, and Doubly Robust."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Sequence


@dataclass(frozen=True)
class LoggedBanditExample:
    """Single logged interaction under a logging policy pi_0 evaluated for target policy pi_e."""

    logging_prob: float
    target_prob: float
    reward: float
    predicted_reward: float  # Direct-method reward model estimate r_hat(x, a_logged)
    target_expected_reward: float  # Direct-method estimate E_{a ~ pi_e}[r_hat(x, a)]


@dataclass(frozen=True)
class EstimatorCI:
    estimate: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class OPEResult:
    """Complete Off-Policy Evaluation suite with Kish Effective Sample Size and bootstrap 95% CIs."""

    n_samples: int
    clip_weight: float
    effective_sample_size: float
    ess_ratio: float
    max_importance_weight: float
    naive_logged_mean: EstimatorCI
    ips: EstimatorCI
    clipped_ips: EstimatorCI
    snips: EstimatorCI
    direct_method: EstimatorCI
    doubly_robust: EstimatorCI


def _point_estimates(logs: Sequence[LoggedBanditExample], clip_weight: float) -> dict[str, float]:
    n = len(logs)
    naive = sum(x.reward for x in logs) / n
    ips_sum = 0.0
    cips_sum = 0.0
    w_sum = 0.0
    dm_sum = 0.0
    dr_sum = 0.0

    for x in logs:
        w = x.target_prob / x.logging_prob
        cw = min(w, clip_weight)
        ips_sum += w * x.reward
        cips_sum += cw * x.reward
        w_sum += w
        dm_sum += x.target_expected_reward
        dr_sum += x.target_expected_reward + w * (x.reward - x.predicted_reward)

    snips = (ips_sum / w_sum) if w_sum > 1e-15 else 0.0
    return {
        "naive": naive,
        "ips": ips_sum / n,
        "clipped_ips": cips_sum / n,
        "snips": snips,
        "dm": dm_sum / n,
        "dr": dr_sum / n,
    }


def evaluate_ope(
    logs: Sequence[LoggedBanditExample],
    clip_weight: float = 10.0,
    bootstrap_rounds: int = 200,
    alpha: float = 0.05,
    seed: int = 2026,
) -> OPEResult:
    """Evaluate target policy value from biased logged bandit/recommender feedback."""
    n = len(logs)
    if n < 5:
        raise ValueError("OPE requires at least 5 logged interactions.")
    for idx, x in enumerate(logs):
        if x.logging_prob <= 0.0 or x.logging_prob > 1.0:
            raise ValueError(f"Row {idx} has invalid logging_prob={x.logging_prob}.")
        if x.target_prob < 0.0 or x.target_prob > 1.0:
            raise ValueError(f"Row {idx} has invalid target_prob={x.target_prob}.")

    weights = [x.target_prob / x.logging_prob for x in logs]
    sum_w = sum(weights)
    sum_w2 = sum(w * w for w in weights)
    ess = (sum_w * sum_w / sum_w2) if sum_w2 > 1e-15 else 0.0
    point = _point_estimates(logs, clip_weight)

    rng = random.Random(seed)
    boot_buckets: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(bootstrap_rounds):
        sample = [logs[rng.randrange(n)] for _ in range(n)]
        est = _point_estimates(sample, clip_weight)
        for k, v in est.items():
            boot_buckets[k].append(v)

    def _ci(key: str) -> EstimatorCI:
        vals = sorted(boot_buckets[key])
        lo_idx = max(0, int(math.floor(0.5 * alpha * (len(vals) - 1))))
        hi_idx = min(len(vals) - 1, int(math.ceil((1.0 - 0.5 * alpha) * (len(vals) - 1))))
        return EstimatorCI(estimate=point[key], ci_low=vals[lo_idx], ci_high=vals[hi_idx])

    return OPEResult(
        n_samples=n,
        clip_weight=clip_weight,
        effective_sample_size=ess,
        ess_ratio=ess / n,
        max_importance_weight=max(weights),
        naive_logged_mean=_ci("naive"),
        ips=_ci("ips"),
        clipped_ips=_ci("clipped_ips"),
        snips=_ci("snips"),
        direct_method=_ci("dm"),
        doubly_robust=_ci("dr"),
    )
