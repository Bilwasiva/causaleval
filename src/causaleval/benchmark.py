"""Reproducible Monte Carlo experimentation & causal-inference benchmark suite for CausalEval."""

from __future__ import annotations

import math
import random
from typing import Any

from .cuped import cupac_ab_test, cuped_ab_test
from .fdr import benjamini_hochberg, holm_bonferroni
from .ope import LoggedBanditExample, evaluate_ope
from .sequential import simulate_peeking_vs_msprt
from .srm import check_srm
from .stats_core import required_sample_size


def run_benchmark(seed: int = 2026) -> dict[str, Any]:
    """Execute 5 end-to-end statistical benchmarks validating SRM, CUPED/CUPAC, mSPRT, OPE, and BH-FDR."""
    rng = random.Random(seed)

    # 1. Sample Ratio Mismatch (clean 50/50 vs 48.2/51.8 bot/routing leak).
    srm_clean = check_srm([10042, 9958], expected_ratios=[0.5, 0.5], alpha=0.001)
    srm_skewed = check_srm([9640, 10360], expected_ratios=[0.5, 0.5], alpha=0.001)

    # 2. CUPED & 2-fold cross-fitted CUPAC variance reduction under realistic heavy noise.
    n_arm = 1500
    true_lift = 0.08
    c_x1, c_x2, c_x3, c_y = [], [], [], []
    t_x1, t_x2, t_x3, t_y = [], [], [], []
    for _ in range(n_arm):
        x1 = rng.gauss(0.0, 1.0)
        x2 = rng.gauss(0.0, 1.0)
        x3 = rng.gauss(0.0, 1.0)
        noise = rng.gauss(0.0, 0.60)
        c_x1.append(x1)
        c_x2.append(x2)
        c_x3.append(x3)
        c_y.append(1.25 * x1 + 0.70 * x2 - 0.45 * x3 + noise)

        tx1 = rng.gauss(0.0, 1.0)
        tx2 = rng.gauss(0.0, 1.0)
        tx3 = rng.gauss(0.0, 1.0)
        tnoise = rng.gauss(0.0, 0.60)
        t_x1.append(tx1)
        t_x2.append(tx2)
        t_x3.append(tx3)
        t_y.append(true_lift + 1.25 * tx1 + 0.70 * tx2 - 0.45 * tx3 + tnoise)

    cuped_res = cuped_ab_test(c_y, c_x1, t_y, t_x1, alpha=0.05)
    cupac_res = cupac_ab_test(
        c_y,
        [[a, b, c] for a, b, c in zip(c_x1, c_x2, c_x3)],
        t_y,
        [[a, b, c] for a, b, c in zip(t_x1, t_x2, t_x3)],
        ridge_lambda=1e-2,
        alpha=0.05,
    )

    # 3. Continuous peeking Type-I error inflation vs always-valid mSPRT.
    peeking = simulate_peeking_vs_msprt(
        n_trials=300,
        checkpoints=(50, 100, 200, 400, 800, 1200),
        alpha=0.05,
        tau_sq=0.04,
        seed=seed,
    )

    # 4. Off-Policy Evaluation under strong exposure bias (3 actions: popular low-CTR vs personalized high-CTR).
    # True reward probabilities per action given user segment s in {0, 1}.
    true_rewards = {
        0: (0.08, 0.24, 0.42),
        1: (0.10, 0.44, 0.18),
    }
    # Logging policy pi_0 heavily over-exposes action 0 (popularity bias).
    pi_0 = {
        0: (0.72, 0.18, 0.10),
        1: (0.72, 0.10, 0.18),
    }
    # Target personalized policy pi_e favors each segment's optimal action.
    pi_e = {
        0: (0.10, 0.25, 0.65),
        1: (0.10, 0.65, 0.25),
    }
    # Imperfect reward model (systematically biased by -0.06 on best arm) to prove DR outperforms both DM & IPS.
    r_hat = {
        0: (0.09, 0.22, 0.35),
        1: (0.11, 0.37, 0.19),
    }

    true_target_value = 0.5 * sum(p * r for p, r in zip(pi_e[0], true_rewards[0])) + 0.5 * sum(
        p * r for p, r in zip(pi_e[1], true_rewards[1])
    )
    logs: list[LoggedBanditExample] = []
    for _ in range(4000):
        seg = 0 if rng.random() < 0.5 else 1
        u = rng.random()
        probs = pi_0[seg]
        if u < probs[0]:
            act = 0
        elif u < probs[0] + probs[1]:
            act = 1
        else:
            act = 2
        reward = 1.0 if rng.random() < true_rewards[seg][act] else 0.0
        target_exp = sum(p * rh for p, rh in zip(pi_e[seg], r_hat[seg]))
        logs.append(
            LoggedBanditExample(
                logging_prob=probs[act],
                target_prob=pi_e[seg][act],
                reward=reward,
                predicted_reward=r_hat[seg][act],
                target_expected_reward=target_exp,
            )
        )
    ope_res = evaluate_ope(logs, clip_weight=10.0, bootstrap_rounds=250, seed=seed)

    # 5. Multiple-hypothesis testing across 20 guardrail metrics (15 true nulls + 5 real signals).
    guardrail_pvals = [
        0.0002,
        0.0009,
        0.0021,
        0.0048,
        0.0095,  # 5 true effects
        0.028,
        0.041,
        0.072,
        0.13,
        0.19,
        0.24,
        0.31,
        0.44,
        0.52,
        0.61,
        0.69,
        0.74,
        0.81,
        0.89,
        0.96,  # 15 true nulls (note 2 naive false positives at alpha=0.05)
    ]
    naive_rej = sum(1 for p in guardrail_pvals if p <= 0.05)
    bh = benjamini_hochberg(guardrail_pvals, alpha=0.05)
    holm = holm_bonferroni(guardrail_pvals, alpha=0.05)

    power_plan = required_sample_size(baseline_std=1.50, mde_abs=0.08, alpha=0.05, power=0.80)

    return {
        "seed": seed,
        "srm": {
            "clean_p_value": round(srm_clean.p_value, 6),
            "clean_srm_detected": srm_clean.srm_detected,
            "skewed_chi2": round(srm_skewed.chi2_stat, 4),
            "skewed_p_value": srm_skewed.p_value,
            "skewed_srm_detected": srm_skewed.srm_detected,
        },
        "variance_reduction": {
            "true_lift": true_lift,
            "raw_lift": round(cuped_res.raw_test.lift_abs, 4),
            "raw_se": round(cuped_res.raw_test.std_error, 4),
            "raw_p_value": round(cuped_res.raw_test.p_value, 6),
            "raw_significant": cuped_res.raw_test.significant,
            "cuped_lift": round(cuped_res.adjusted_test.lift_abs, 4),
            "cuped_se": round(cuped_res.adjusted_test.std_error, 4),
            "cuped_p_value": round(cuped_res.adjusted_test.p_value, 6),
            "cuped_variance_reduction_pct": round(cuped_res.variance_reduction_pct, 2),
            "cuped_ess_multiplier": round(cuped_res.effective_sample_multiplier, 2),
            "cupac_lift": round(cupac_res.cuped.adjusted_test.lift_abs, 4),
            "cupac_se": round(cupac_res.cuped.adjusted_test.std_error, 4),
            "cupac_p_value": round(cupac_res.cuped.adjusted_test.p_value, 6),
            "cupac_significant": cupac_res.cuped.adjusted_test.significant,
            "cupac_variance_reduction_pct": round(cupac_res.cuped.variance_reduction_pct, 2),
            "cupac_ess_multiplier": round(cupac_res.cuped.effective_sample_multiplier, 2),
        },
        "sequential_peeking": {
            "n_trials": peeking.n_trials,
            "checkpoints": list(peeking.checkpoints),
            "alpha": peeking.alpha,
            "naive_peeking_fpr": round(peeking.naive_false_positive_rate, 4),
            "msprt_always_valid_fpr": round(peeking.msprt_false_positive_rate, 4),
            "naive_inflation_factor": round(peeking.inflation_factor, 2),
        },
        "off_policy_evaluation": {
            "n_samples": ope_res.n_samples,
            "true_target_value": round(true_target_value, 4),
            "naive_logged_mean": round(ope_res.naive_logged_mean.estimate, 4),
            "naive_abs_error": round(abs(ope_res.naive_logged_mean.estimate - true_target_value), 4),
            "dm_estimate": round(ope_res.direct_method.estimate, 4),
            "dm_abs_error": round(abs(ope_res.direct_method.estimate - true_target_value), 4),
            "ips_estimate": round(ope_res.ips.estimate, 4),
            "ips_abs_error": round(abs(ope_res.ips.estimate - true_target_value), 4),
            "snips_estimate": round(ope_res.snips.estimate, 4),
            "snips_abs_error": round(abs(ope_res.snips.estimate - true_target_value), 4),
            "dr_estimate": round(ope_res.doubly_robust.estimate, 4),
            "dr_ci_95": [round(ope_res.doubly_robust.ci_low, 4), round(ope_res.doubly_robust.ci_high, 4)],
            "dr_abs_error": round(abs(ope_res.doubly_robust.estimate - true_target_value), 4),
            "dr_covers_truth": ope_res.doubly_robust.ci_low <= true_target_value <= ope_res.doubly_robust.ci_high,
            "effective_sample_size": round(ope_res.effective_sample_size, 1),
            "ess_ratio": round(ope_res.ess_ratio, 4),
        },
        "multiple_testing": {
            "m_hypotheses": len(guardrail_pvals),
            "true_signals": 5,
            "naive_rejected": naive_rej,
            "bh_fdr_rejected": bh.num_rejected,
            "bh_false_discoveries": sum(1 for r in bh.rejected[5:] if r),
            "holm_fwer_rejected": holm.num_rejected,
            "holm_false_discoveries": sum(1 for r in holm.rejected[5:] if r),
        },
        "power_plan_example": {
            "baseline_std": power_plan.baseline_std,
            "mde_abs": power_plan.mde_abs,
            "n_per_arm": power_plan.n_control,
            "total_sample_size": power_plan.total_sample_size,
        },
    }
