"""Analytical and Monte Carlo unit tests for CausalEval."""

from __future__ import annotations

import math
import unittest

from causaleval import (
    LoggedBanditExample,
    benjamini_hochberg,
    bonferroni,
    check_srm,
    chi2_sf,
    cupac_ab_test,
    cuped_ab_test,
    evaluate_ope,
    holm_bonferroni,
    msprt_test,
    norm_cdf,
    norm_ppf,
    norm_sf,
    required_sample_size,
    run_benchmark,
    student_t_two_sided_pvalue,
    welch_ttest,
)
from causaleval.cli import main as cli_main


class TestCausalEval(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = run_benchmark(seed=2026)

    def test_special_functions_analytical_identities(self) -> None:
        # Inverse normal CDF accuracy across tails and center.
        for p in (1e-6, 0.001, 0.025, 0.5, 0.975, 0.999, 1.0 - 1e-6):
            z = norm_ppf(p)
            self.assertAlmostEqual(norm_cdf(z), p, places=9)

        # Chi-square df=1 exact identity: P(Chi2_1 >= x) == 2 * norm_sf(sqrt(x)).
        for x in (0.5, 3.84145882, 10.82756617, 25.0):
            self.assertAlmostEqual(chi2_sf(x, df=1), 2.0 * norm_sf(math.sqrt(x)), places=8)

        # Chi-square df=2 exact identity: P(Chi2_2 >= x) == exp(-x / 2).
        for x in (0.2, 2.0, 5.99146455, 13.81551056):
            self.assertAlmostEqual(chi2_sf(x, df=2), math.exp(-0.5 * x), places=10)

        # Student-t df=1 (Cauchy) exact two-sided tail: 1 - (2/pi)*atan(|t|).
        for t in (0.0, 1.0, 3.0, 12.706204736):
            expected = 1.0 - (2.0 / math.pi) * math.atan(abs(t))
            self.assertAlmostEqual(student_t_two_sided_pvalue(t, df=1.0), expected, places=7)

    def test_srm_and_cli_exit_codes(self) -> None:
        clean = check_srm([5012, 4988], expected_ratios=[0.5, 0.5], alpha=0.001)
        self.assertFalse(clean.srm_detected)
        skew = check_srm([4750, 5250], expected_ratios=[0.5, 0.5], alpha=0.001)
        self.assertTrue(skew.srm_detected)
        self.assertLess(skew.p_value, 1e-6)

        self.assertEqual(cli_main(["srm", "--counts", "5012,4988"]), 0)
        self.assertEqual(cli_main(["srm", "--counts", "4750,5250"]), 1)
        self.assertEqual(cli_main(["power", "--std", "1.5", "--mde", "0.08"]), 0)

    def test_cuped_and_cupac_variance_reduction(self) -> None:
        vr = self.report["variance_reduction"]
        self.assertGreater(vr["cuped_variance_reduction_pct"], 50.0)
        self.assertGreater(vr["cupac_variance_reduction_pct"], vr["cuped_variance_reduction_pct"])
        self.assertGreater(vr["cupac_variance_reduction_pct"], 80.0)
        self.assertTrue(vr["cupac_significant"])

    def test_msprt_controls_peeking_type1_error(self) -> None:
        seq = self.report["sequential_peeking"]
        self.assertGreater(seq["naive_peeking_fpr"], 0.10)
        self.assertLessEqual(seq["msprt_always_valid_fpr"], 0.05)

        # Also check power under a clear non-null effect.
        c = [0.0 + (i % 5) * 0.1 for i in range(400)]
        t = [0.5 + (i % 5) * 0.1 for i in range(400)]
        res = msprt_test(c, t, alpha=0.05)
        self.assertTrue(res.significant)
        self.assertGreater(res.cs_low, 0.0)

    def test_ope_doubly_robust_recovery_and_ess(self) -> None:
        ope = self.report["off_policy_evaluation"]
        # Naive logged mean is heavily biased by popularity logging policy; DR recovers ground truth.
        self.assertGreater(ope["naive_abs_error"], 0.10)
        self.assertLess(ope["dr_abs_error"], 0.025)
        self.assertLess(ope["dr_abs_error"], ope["dm_abs_error"])
        self.assertTrue(ope["dr_covers_truth"])
        self.assertGreater(ope["effective_sample_size"], 500.0)

    def test_multiple_testing_monotonicity_and_control(self) -> None:
        pvals = [0.001, 0.004, 0.02, 0.04, 0.50, 0.90]
        bh = benjamini_hochberg(pvals, alpha=0.05)
        holm = holm_bonferroni(pvals, alpha=0.05)
        bonf = bonferroni(pvals, alpha=0.05)
        self.assertGreaterEqual(bh.num_rejected, holm.num_rejected)
        self.assertGreaterEqual(holm.num_rejected, bonf.num_rejected)
        for q_bh, q_holm, q_bonf in zip(bh.adjusted_p_values, holm.adjusted_p_values, bonf.adjusted_p_values):
            self.assertLessEqual(q_bh, q_holm + 1e-12)
            self.assertLessEqual(q_holm, q_bonf + 1e-12)

        self.assertEqual(cli_main(["benchmark", "--seed", "2026", "--json"]), 0)


if __name__ == "__main__":
    unittest.main()
