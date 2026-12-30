# CausalEval

[![CI](https://github.com/Bilwasiva/causaleval/actions/workflows/ci.yml/badge.svg)](https://github.com/Bilwasiva/causaleval/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20stdlib%20only-0d9488.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

**Zero-dependency experimentation, CUPED/CUPAC variance reduction, always-valid mSPRT sequential testing, Sample Ratio Mismatch (SRM), and Doubly Robust Off-Policy Evaluation for ML & recommender systems.**

Pure Python 3.10–3.13 standard library—no NumPy, no SciPy, no statsmodels required. Exact special functions (Acklam + Halley normal inverse, regularized incomplete gamma $\chi^2$, regularized incomplete beta Student-$t$) implemented from first principles.

---

## Core Capabilities

| Module | Method | Production Problem Solved |
|---|---|---|
| `srm.py` | Multi-arm Pearson $\chi^2$ SRM gate | Catches traffic-splitting, bot-filtering, and telemetry bugs before analyzing biased experiments |
| `cuped.py` | **CUPED** & 2-fold cross-fitted **CUPAC** (Ridge) | Slashes metric variance by 60%–86% using pre-experiment covariates (2.5×–7.3× effective traffic) without overfitting bias |
| `sequential.py` | Always-Valid **mSPRT** (Johari et al.) | Eliminates false-positive inflation from continuous dashboard peeking via anytime-valid p-values & confidence sequences |
| `ope.py` | **IPS, Clipped IPS, SNIPS, DM, Doubly Robust** + Kish ESS | Evaluates counterfactual ranking/bandit policies from exposure-biased production logs with bootstrap 95% CIs |
| `fdr.py` | **Benjamini–Hochberg (FDR)**, **Holm–Bonferroni (FWER)** | Prevents false alerts across 20+ guardrail metrics in experiment scorecards |
| `stats_core.py` | Exact Welch $t$-test & Power Planner | Exact unequal-variance $t$-tests and MDE sample-size planning |

---

## Installation

```bash
pip install git+https://github.com/Bilwasiva/causaleval.git
```

---

## Executed Benchmark Results

Reproduce directly via `causaleval benchmark --seed 2026`:

| Benchmark Pillar | Baseline / Naive | CausalEval Result |
|---|---|---|
| **SRM Integrity Gate** | Clean 50/50 split (`p = 0.5525`, PASS) | Skewed 48.2/51.8 caught: $\chi^2 = 25.92$, **$p = 3.56 \times 10^{-7}$** (`SRM_DETECTED`) |
| **Variance Reduction (CUPED / CUPAC)** | Raw Welch SE = `0.0591` | **CUPED:** `-60.43%` var (**2.53×** traffic) · **3-feature CUPAC:** **`-86.26%` var** (**7.28×** traffic, SE `0.0219`, $p = 4 \times 10^{-6}$) |
| **Peeking Type-I Error (300 null trials × 6 looks)** | Naive Welch peeking FPR = **`15.67%`** (**3.13×** $\alpha$) | **Always-Valid mSPRT FPR = `0.33%`** (strictly $\le 0.05$) |
| **Off-Policy Eval (4,000 logs, True = `0.3410`)** | Naive = `0.1530` (err `0.1880`), DM = `0.2952` (err `0.0458`) | **Doubly Robust = `0.3624`** (95% CI `[0.3277, 0.3962]`, err `0.0214`, covers truth, ESS = `872.8`) |
| **Multi-Metric Guardrails (20 metrics: 5 real, 15 null)** | Naive uncorrected: `7` rejected (`2` false alerts) | **BH-FDR: `5/5` real signals, `0` false discoveries** · Holm-FWER: `3`, `0` false |

---

## Quickstart

```python
from causaleval import check_srm, cuped_ab_test, msprt_test, benjamini_hochberg

# 1. Fail-fast SRM check (CI-ready)
srm = check_srm([9640, 10360], expected_ratios=[0.5, 0.5], alpha=0.001)
assert srm.srm_detected  # chi2=25.92, p=3.56e-07

# 2. Always-valid sequential test safe under arbitrary peeking
seq = msprt_test(control_outcomes, treatment_outcomes, alpha=0.05)
print(f"Always-valid p={seq.always_valid_p:.4f}, 95% CS=[{seq.cs_low:.4f}, {seq.cs_high:.4f}]")
```

### CLI Commands

```bash
# Run the complete 5-pillar reproducible Monte Carlo benchmark
causaleval benchmark --seed 2026

# Gate CI / experiment pipelines on Sample Ratio Mismatch (exit 1 if SRM detected)
causaleval srm --counts 9640,10360 --ratios 0.5,0.5 --alpha 0.001

# Compute required sample sizes per arm for a target MDE and power
causaleval power --std 1.5 --mde 0.08 --alpha 0.05 --power 0.80
```

---

## Architecture & Citation

See [ARCHITECTURE.md](ARCHITECTURE.md) for mathematical formulations and numerical guarantees, and [CITATION.cff](CITATION.cff) for citation metadata.

**Author:** Bilwasiva Basu Mallick — [Portfolio](https://bilwasiva.github.io/) · [System Architecture Spec](https://bilwasiva.github.io/projects/#spec=causaleval-oss) · [GitHub](https://github.com/Bilwasiva)
