"""CausalEval: Zero-dependency experimentation, CUPED/CUPAC, always-valid mSPRT, SRM, and Off-Policy Evaluation."""

from .benchmark import run_benchmark
from .cuped import CUPACResult, CUPEDResult, cupac_ab_test, cuped_ab_test
from .fdr import MultipleTestingResult, benjamini_hochberg, bonferroni, holm_bonferroni
from .ope import EstimatorCI, LoggedBanditExample, OPEResult, evaluate_ope
from .sequential import MSPRTResult, PeekingSimulationResult, msprt_test, simulate_peeking_vs_msprt
from .srm import SRMResult, check_srm
from .stats_core import (
    PowerPlanResult,
    WelchTestResult,
    chi2_sf,
    norm_cdf,
    norm_ppf,
    norm_sf,
    required_sample_size,
    student_t_ppf,
    student_t_two_sided_pvalue,
    welch_ttest,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "CUPACResult",
    "CUPEDResult",
    "EstimatorCI",
    "LoggedBanditExample",
    "MSPRTResult",
    "MultipleTestingResult",
    "OPEResult",
    "PeekingSimulationResult",
    "PowerPlanResult",
    "SRMResult",
    "WelchTestResult",
    "benjamini_hochberg",
    "bonferroni",
    "check_srm",
    "chi2_sf",
    "cupac_ab_test",
    "cuped_ab_test",
    "evaluate_ope",
    "holm_bonferroni",
    "msprt_test",
    "norm_cdf",
    "norm_ppf",
    "norm_sf",
    "required_sample_size",
    "run_benchmark",
    "simulate_peeking_vs_msprt",
    "student_t_ppf",
    "student_t_two_sided_pvalue",
    "welch_ttest",
]
