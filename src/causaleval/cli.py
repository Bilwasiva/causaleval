"""Command-line interface for CausalEval."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys

from .benchmark import run_benchmark
from .srm import check_srm
from .stats_core import required_sample_size


def _cmd_benchmark(args: argparse.Namespace) -> int:
    report = run_benchmark(seed=args.seed)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    srm = report["srm"]
    vr = report["variance_reduction"]
    seq = report["sequential_peeking"]
    ope = report["off_policy_evaluation"]
    mt = report["multiple_testing"]

    print(f"CausalEval v1.0.0 — Experimentation & Causal Inference Benchmark (seed={args.seed})")
    print("=" * 72)
    print(
        f"[SRM]    Clean 50/50 p={srm['clean_p_value']:.4f} (SRM={srm['clean_srm_detected']}) | "
        f"Skewed 48.2/51.8 chi2={srm['skewed_chi2']:.2f}, p={srm['skewed_p_value']:.2e} (SRM={srm['skewed_srm_detected']})"
    )
    print(
        f"[CUPED]  Raw SE={vr['raw_se']:.4f} (p={vr['raw_p_value']:.4f}, sig={vr['raw_significant']}) -> "
        f"CUPED VR={vr['cuped_variance_reduction_pct']:.2f}% ({vr['cuped_ess_multiplier']:.2f}x traffic)"
    )
    print(
        f"[CUPAC]  3-feature cross-fitted CUPAC: SE={vr['cupac_se']:.4f} (p={vr['cupac_p_value']:.6f}, sig={vr['cupac_significant']}) | "
        f"VR={vr['cupac_variance_reduction_pct']:.2f}% ({vr['cupac_ess_multiplier']:.2f}x traffic)"
    )
    print(
        f"[mSPRT]  {seq['n_trials']} null trials x {len(seq['checkpoints'])} looks: "
        f"Naive Peeking FPR={seq['naive_peeking_fpr']:.4f} ({seq['naive_inflation_factor']:.2f}x alpha) vs "
        f"Always-Valid mSPRT FPR={seq['msprt_always_valid_fpr']:.4f} (<= {seq['alpha']:.2f})"
    )
    print(
        f"[OPE]    True Value={ope['true_target_value']:.4f} | Naive={ope['naive_logged_mean']:.4f} (err {ope['naive_abs_error']:.4f}) | "
        f"DM={ope['dm_estimate']:.4f} (err {ope['dm_abs_error']:.4f}) | "
        f"DR={ope['dr_estimate']:.4f} 95% CI {ope['dr_ci_95']} (err {ope['dr_abs_error']:.4f}, covers={ope['dr_covers_truth']})"
    )
    print(
        f"[FDR]    20 guardrails (5 real, 15 null): Naive={mt['naive_rejected']} rejected | "
        f"BH-FDR={mt['bh_fdr_rejected']} ({mt['bh_false_discoveries']} false) | "
        f"Holm-FWER={mt['holm_fwer_rejected']} ({mt['holm_false_discoveries']} false)"
    )
    return 0


def _cmd_srm(args: argparse.Namespace) -> int:
    counts = [int(x.strip()) for x in args.counts.split(",") if x.strip()]
    ratios = [float(x.strip()) for x in args.ratios.split(",") if x.strip()] if args.ratios else None
    res = check_srm(counts, expected_ratios=ratios, alpha=args.alpha)
    if args.json:
        print(json.dumps(asdict(res), indent=2))
    else:
        status = "SRM_DETECTED" if res.srm_detected else "PASS"
        print(
            f"[{status}] counts={list(res.observed_counts)} chi2={res.chi2_stat:.4f} "
            f"df={res.df} p={res.p_value:.3e} (alpha={res.alpha})"
        )
    return 1 if res.srm_detected else 0


def _cmd_power(args: argparse.Namespace) -> int:
    plan = required_sample_size(
        baseline_std=args.std,
        mde_abs=args.mde,
        alpha=args.alpha,
        power=args.power,
        allocation_ratio=args.ratio,
    )
    if args.json:
        print(json.dumps(asdict(plan), indent=2))
    else:
        print(
            f"Power Plan (alpha={plan.alpha}, power={plan.power}, MDE={plan.mde_abs}, std={plan.baseline_std}): "
            f"control={plan.n_control:,} | treatment={plan.n_treatment:,} | total={plan.total_sample_size:,}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="causaleval",
        description="Zero-dependency experimentation, CUPED/CUPAC, always-valid mSPRT, SRM, and Off-Policy Evaluation CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("benchmark", help="Run the 5-pillar statistical & causal benchmark suite.")
    p_bench.add_argument("--seed", type=int, default=2026)
    p_bench.add_argument("--json", action="store_true")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_srm = sub.add_parser("srm", help="Run a multi-arm Sample Ratio Mismatch chi-square check (exit 1 on SRM).")
    p_srm.add_argument("--counts", required=True, help="Comma-separated observed arm counts, e.g. 9640,10360")
    p_srm.add_argument("--ratios", default=None, help="Optional comma-separated expected ratios, e.g. 0.5,0.5")
    p_srm.add_argument("--alpha", type=float, default=0.001)
    p_srm.add_argument("--json", action="store_true")
    p_srm.set_defaults(func=_cmd_srm)

    p_pow = sub.add_parser("power", help="Compute required sample size per arm for a target MDE and power.")
    p_pow.add_argument("--std", type=float, required=True, help="Baseline metric standard deviation.")
    p_pow.add_argument("--mde", type=float, required=True, help="Minimum detectable absolute effect.")
    p_pow.add_argument("--alpha", type=float, default=0.05)
    p_pow.add_argument("--power", type=float, default=0.80)
    p_pow.add_argument("--ratio", type=float, default=1.0, help="Treatment/control allocation ratio.")
    p_pow.add_argument("--json", action="store_true")
    p_pow.set_defaults(func=_cmd_power)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
