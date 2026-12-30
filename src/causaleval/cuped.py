"""CUPED (single-covariate) and cross-fitted CUPAC (multi-covariate Ridge) variance reduction."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from .stats_core import WelchTestResult, sample_mean_var, welch_ttest


@dataclass(frozen=True)
class CUPEDResult:
    """Comparison of raw vs CUPED-adjusted two-arm A/B experiment results."""

    raw_test: WelchTestResult
    adjusted_test: WelchTestResult
    theta: float
    pooled_raw_variance: float
    pooled_adjusted_variance: float
    variance_reduction_pct: float
    effective_sample_multiplier: float
    correlation_r: float


def cuped_ab_test(
    control_y: Sequence[float],
    control_x: Sequence[float],
    treatment_y: Sequence[float],
    treatment_x: Sequence[float],
    alpha: float = 0.05,
) -> CUPEDResult:
    """Exact Deng et al. (WSDM 2013) CUPED variance reduction with pooled covariate theta."""
    if len(control_y) != len(control_x) or len(treatment_y) != len(treatment_x):
        raise ValueError("Outcome y and pre-experiment covariate x must have identical lengths per arm.")
    if len(control_y) < 3 or len(treatment_y) < 3:
        raise ValueError("Each arm requires at least 3 observations for CUPED.")

    raw_test = welch_ttest(control_y, treatment_y, alpha=alpha)

    all_y = list(control_y) + list(treatment_y)
    all_x = list(control_x) + list(treatment_x)
    n_total = len(all_y)
    mean_y = sum(all_y) / n_total
    mean_x = sum(all_x) / n_total

    cov_xy = sum((y - mean_y) * (x - mean_x) for y, x in zip(all_y, all_x)) / (n_total - 1)
    var_x = sum((x - mean_x) ** 2 for x in all_x) / (n_total - 1)
    var_y = sum((y - mean_y) ** 2 for y in all_y) / (n_total - 1)

    theta = cov_xy / var_x if var_x > 1e-15 else 0.0
    corr = cov_xy / math.sqrt(var_x * var_y) if (var_x > 1e-15 and var_y > 1e-15) else 0.0

    adj_control = [y - theta * (x - mean_x) for y, x in zip(control_y, control_x)]
    adj_treatment = [y - theta * (x - mean_x) for y, x in zip(treatment_y, treatment_x)]
    adj_test = welch_ttest(adj_control, adj_treatment, alpha=alpha)

    _, vc_raw = sample_mean_var(control_y)
    _, vt_raw = sample_mean_var(treatment_y)
    _, vc_adj = sample_mean_var(adj_control)
    _, vt_adj = sample_mean_var(adj_treatment)

    pooled_raw = 0.5 * (vc_raw + vt_raw)
    pooled_adj = 0.5 * (vc_adj + vt_adj)
    vr_frac = (1.0 - pooled_adj / pooled_raw) if pooled_raw > 1e-15 else 0.0
    vr_pct = 100.0 * vr_frac
    ess_mult = (pooled_raw / pooled_adj) if pooled_adj > 1e-15 else 1.0

    return CUPEDResult(
        raw_test=raw_test,
        adjusted_test=adj_test,
        theta=theta,
        pooled_raw_variance=pooled_raw,
        pooled_adjusted_variance=pooled_adj,
        variance_reduction_pct=vr_pct,
        effective_sample_multiplier=ess_mult,
        correlation_r=corr,
    )


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve Ax = b via Gaussian elimination with partial pivoting (pure Python)."""
    n = len(b)
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-14:
            raise ValueError("Singular matrix encountered in Ridge/OLS solver.")
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= pivot
        for r in range(n):
            if r != col:
                factor = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _fit_ridge(features: Sequence[Sequence[float]], targets: Sequence[float], ridge_lambda: float) -> list[float]:
    """Fit linear predictor with intercept via Ridge normal equations (X^T X + lambda I) w = X^T y."""
    p = len(features[0])
    d = p + 1  # index 0 is intercept
    xtx = [[0.0] * d for _ in range(d)]
    xty = [0.0] * d

    for row, y in zip(features, targets):
        vec = [1.0] + [float(v) for v in row]
        for i in range(d):
            vi = vec[i]
            xty[i] += vi * y
            for j in range(i, d):
                xtx[i][j] += vi * vec[j]

    for i in range(d):
        for j in range(i):
            xtx[i][j] = xtx[j][i]
        if i > 0:  # do not regularize intercept
            xtx[i][i] += ridge_lambda

    return _solve_linear_system(xtx, xty)


def _predict_linear(weights: Sequence[float], row: Sequence[float]) -> float:
    return weights[0] + sum(w * x for w, x in zip(weights[1:], row))


@dataclass(frozen=True)
class CUPACResult:
    """Multi-covariate cross-fitted CUPAC variance-reduction result."""

    cuped: CUPEDResult
    num_features: int
    ridge_lambda: float
    cross_fitted: bool


def cupac_ab_test(
    control_y: Sequence[float],
    control_features: Sequence[Sequence[float]],
    treatment_y: Sequence[float],
    treatment_features: Sequence[Sequence[float]],
    ridge_lambda: float = 1e-2,
    alpha: float = 0.05,
) -> CUPACResult:
    """2-fold cross-fitted CUPAC (Tang et al. / DoorDash) combining multiple pre-experiment features into a CUPED covariate."""
    nc = len(control_y)
    nt = len(treatment_y)
    if nc != len(control_features) or nt != len(treatment_features):
        raise ValueError("Feature rows must match outcome length for each arm.")
    if nc < 4 or nt < 4:
        raise ValueError("At least 4 observations per arm are required for 2-fold cross-fitted CUPAC.")

    all_y = list(control_y) + list(treatment_y)
    all_f = [list(r) for r in control_features] + [list(r) for r in treatment_features]
    n_total = len(all_y)
    num_features = len(all_f[0])

    # Deterministic alternating 2-fold split so out-of-fold predictions are completely free of overfitting bias.
    fold0_idx = [i for i in range(n_total) if i % 2 == 0]
    fold1_idx = [i for i in range(n_total) if i % 2 == 1]

    w_from_0 = _fit_ridge([all_f[i] for i in fold0_idx], [all_y[i] for i in fold0_idx], ridge_lambda)
    w_from_1 = _fit_ridge([all_f[i] for i in fold1_idx], [all_y[i] for i in fold1_idx], ridge_lambda)

    oof_preds = [0.0] * n_total
    for i in fold0_idx:
        oof_preds[i] = _predict_linear(w_from_1, all_f[i])
    for i in fold1_idx:
        oof_preds[i] = _predict_linear(w_from_0, all_f[i])

    c_pred = oof_preds[:nc]
    t_pred = oof_preds[nc:]
    cuped_res = cuped_ab_test(control_y, c_pred, treatment_y, t_pred, alpha=alpha)

    return CUPACResult(
        cuped=cuped_res,
        num_features=num_features,
        ridge_lambda=ridge_lambda,
        cross_fitted=True,
    )
