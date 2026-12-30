"""Pure-Python exact special functions, Welch t-tests, and experiment power analysis."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


def norm_cdf(z: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def norm_sf(z: float) -> float:
    """Standard normal survival function (1 - CDF) without upper-tail cancellation."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation + 1 Halley refinement)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability p must lie in (0, 1), got {p}.")

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r) + 1.0
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )

    # Single Halley refinement step for full float64 precision.
    err = norm_cdf(x) - p
    pdf = math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    if pdf > 0.0:
        u = err / pdf
        x -= u / (1.0 + 0.5 * x * u)
    return x


def _gammainc_lower_series(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x) via power series."""
    if x <= 0.0:
        return 0.0
    gln = math.lgamma(a)
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(500):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) < abs(total) * 1e-14:
            break
    return total * math.exp(-x + a * math.log(x) - gln)


def _gammainc_upper_cf(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) via modified Lentz continued fraction."""
    gln = math.lgamma(a)
    tiny = 1e-30
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if abs(b) > tiny else 1.0 / tiny
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi2_sf(x: float, df: int) -> float:
    """Exact upper tail probability P(Chi2_df >= x) via regularized incomplete gamma."""
    if df < 1:
        raise ValueError("Degrees of freedom df must be >= 1.")
    if x <= 0.0:
        return 1.0
    a = 0.5 * df
    z = 0.5 * x
    if z < a + 1.0:
        return max(0.0, min(1.0, 1.0 - _gammainc_lower_series(a, z)))
    return max(0.0, min(1.0, _gammainc_upper_cf(a, z)))


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    tiny = 1e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Exact regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_pvalue(t_stat: float, df: float) -> float:
    """Exact two-sided Student-t p-value using regularized incomplete beta."""
    if df <= 0.0:
        raise ValueError("Degrees of freedom must be > 0.")
    if df > 1e5:
        return 2.0 * norm_sf(abs(t_stat))
    x = df / (df + t_stat * t_stat)
    return max(0.0, min(1.0, regularized_incomplete_beta(0.5 * df, 0.5, x)))


def student_t_ppf(p: float, df: float) -> float:
    """Inverse Student-t CDF via Cornish-Fisher initial guess + bisection refinement."""
    if not (0.0 < p < 1.0):
        raise ValueError("p must lie in (0, 1).")
    if df > 1e5:
        return norm_ppf(p)
    if p < 0.5:
        return -student_t_ppf(1.0 - p, df)
    target_two_sided = 2.0 * (1.0 - p)
    lo, hi = 0.0, max(norm_ppf(p) * 1.5, 4.0)
    while student_t_two_sided_pvalue(hi, df) > target_two_sided:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_pvalue(mid, df) > target_two_sided:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def sample_mean_var(values: Sequence[float]) -> tuple[float, float]:
    n = len(values)
    if n < 2:
        raise ValueError("At least 2 observations are required to compute sample variance.")
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return mean, var


@dataclass(frozen=True)
class WelchTestResult:
    """Structured result from a two-sample Welch t-test."""

    n_control: int
    n_treatment: int
    control_mean: float
    treatment_mean: float
    lift_abs: float
    lift_rel_pct: float | None
    std_error: float
    t_stat: float
    df: float
    p_value: float
    ci_low: float
    ci_high: float
    alpha: float
    significant: bool


def welch_ttest(
    control: Sequence[float],
    treatment: Sequence[float],
    alpha: float = 0.05,
) -> WelchTestResult:
    """Two-sided Welch's unequal-variance t-test with exact Student-t p-value and CI."""
    nc = len(control)
    nt = len(treatment)
    if nc < 2 or nt < 2:
        raise ValueError("Both control and treatment require at least 2 observations.")
    mc, vc = sample_mean_var(control)
    mt, vt = sample_mean_var(treatment)
    diff = mt - mc
    se_sq = vc / nc + vt / nt
    se = math.sqrt(se_sq)

    if se == 0.0:
        t_stat = 0.0 if diff == 0.0 else math.copysign(float("inf"), diff)
        df = float(nc + nt - 2)
        p_val = 1.0 if diff == 0.0 else 0.0
        ci_lo, ci_hi = diff, diff
    else:
        t_stat = diff / se
        num = se_sq * se_sq
        den = ((vc / nc) ** 2) / (nc - 1) + ((vt / nt) ** 2) / (nt - 1)
        df = num / den if den > 0.0 else float(nc + nt - 2)
        p_val = student_t_two_sided_pvalue(t_stat, df)
        t_crit = student_t_ppf(1.0 - 0.5 * alpha, df)
        ci_lo = diff - t_crit * se
        ci_hi = diff + t_crit * se

    rel = (100.0 * diff / mc) if abs(mc) > 1e-12 else None
    return WelchTestResult(
        n_control=nc,
        n_treatment=nt,
        control_mean=mc,
        treatment_mean=mt,
        lift_abs=diff,
        lift_rel_pct=rel,
        std_error=se,
        t_stat=t_stat,
        df=df,
        p_value=p_val,
        ci_low=ci_lo,
        ci_high=ci_hi,
        alpha=alpha,
        significant=p_val < alpha,
    )


@dataclass(frozen=True)
class PowerPlanResult:
    """Required per-arm and total sample sizes for a two-arm A/B experiment."""

    n_control: int
    n_treatment: int
    total_sample_size: int
    mde_abs: float
    baseline_std: float
    alpha: float
    power: float
    allocation_ratio: float


def required_sample_size(
    baseline_std: float,
    mde_abs: float,
    alpha: float = 0.05,
    power: float = 0.80,
    allocation_ratio: float = 1.0,
) -> PowerPlanResult:
    """Compute required sample sizes per arm for a two-sided normal-approximation A/B test."""
    if baseline_std <= 0.0 or mde_abs <= 0.0:
        raise ValueError("baseline_std and mde_abs must be strictly positive.")
    if allocation_ratio <= 0.0:
        raise ValueError("allocation_ratio must be strictly positive.")
    z_alpha = norm_ppf(1.0 - 0.5 * alpha)
    z_beta = norm_ppf(power)
    k = allocation_ratio
    nc = math.ceil(((z_alpha + z_beta) ** 2) * (baseline_std ** 2) * (1.0 + 1.0 / k) / (mde_abs ** 2))
    nt = math.ceil(nc * k)
    return PowerPlanResult(
        n_control=nc,
        n_treatment=nt,
        total_sample_size=nc + nt,
        mde_abs=mde_abs,
        baseline_std=baseline_std,
        alpha=alpha,
        power=power,
        allocation_ratio=allocation_ratio,
    )
