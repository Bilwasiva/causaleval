# CausalEval Architecture

CausalEval provides a self-contained, zero-dependency statistical kernel for modern online experimentation, recommender systems, and causal evaluation.

## Pipeline Stages

```text
Experiment Logs / Pre-Period Covariates / Bandit Propensity Logs
        │
        ▼
[1] SRM Integrity Gate (`srm.py`)
        └── Exact Pearson chi-square goodness-of-fit via regularized incomplete gamma Q(df/2, chi2/2).
            Blocks downstream analysis whenever routing/bot/logging skew breaks randomization.
        │
        ▼
[2] Variance Reduction (`cuped.py`)
        ├── CUPED: Pooled theta = Cov(Y, X) / Var(X), Y_adj = Y - theta * (X - X_bar).
        └── Cross-Fitted CUPAC: 2-fold out-of-fold Ridge regression (pure-Python Gaussian elimination
            with partial pivoting) collapsing K pre-period features into an unbiased covariate.
        │
        ▼
[3] Valid Inference (`stats_core.py`, `sequential.py`)
        ├── Fixed-Horizon: Welch unequal-variance t-test with exact Student-t incomplete beta CDF.
        └── Always-Valid Sequential: Johari et al. normal mixture SPRT (mSPRT) yielding anytime-valid
            p-values p_av = min(1, 1 / Lambda_n) and confidence sequences immune to continuous peeking.
        │
        ▼
[4] Off-Policy Evaluation (`ope.py`)
        └── Evaluates counterfactual target policies pi_e from biased logging policy pi_0 via:
            IPS, Clipped IPS, SNIPS, Direct Method, Doubly Robust (DR), Kish ESS, and bootstrap 95% CIs.
        │
        ▼
[5] Multi-Metric Scorecard Control (`fdr.py`)
        └── Benjamini-Hochberg (FDR), Holm-Bonferroni (step-down FWER), and Bonferroni.
```

## Mathematical Exactness (Zero External Dependencies)

- **Normal quantile (`norm_ppf`):** Acklam's rational approximation refined with 1 Halley iteration (`< 1e-12` error across `(1e-6, 1-1e-6)`).
- **$\chi^2$ tail (`chi2_sf`):** Dual-regime series + modified Lentz continued fraction for the regularized incomplete gamma function.
- **Student-$t$ tail (`student_t_two_sided_pvalue`):** Modified Lentz continued fraction for the regularized incomplete beta function $I_x(\nu/2, 1/2)$.
- **2-Fold Cross-Fitted CUPAC:** Guarantees out-of-fold predictions are independent of within-fold outcome noise, preventing the finite-sample optimism bias of naive in-sample regression adjustment.
