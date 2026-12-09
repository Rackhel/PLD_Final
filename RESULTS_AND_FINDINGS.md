# Model Selection Under Covariate Shift — Results and Findings

**Project:** *Predictive Learning from Data* course research project (group of three)
**Working title:** *Which Model-Selection Criterion Survives Covariate Shift? VC Penalization, AIC/BIC, and Cross-Validation on Small Samples*
**Updated:** 2026-12-02. The four synthetic scenarios and three real-data runs are complete; final report and slides are being prepared.
**Numbers in this file** are copied from the result CSVs (`summary`, `paired_vs_baselines`, `fixed_degree_table`, `ess`) produced by the scripts listed in Section 8. Nothing here is a formal significance claim (see Section 6).

---

## 1. One-paragraph summary

We compared criteria for choosing a polynomial degree from small training samples when test inputs are shifted from training inputs. The criteria were AIC/BIC variants, practical VC penalization, 5-fold cross-validation (CV), and 5-fold importance-weighted CV (IWCV, using exact weights). The study used four synthetic scenarios and three real-data univariate cases: Abalone shell weight → rings, Airfoil frequency → sound pressure level, and Power Plant ambient temperature → electrical output. The outcome is the *regret ratio*: selected-model test MSE divided by the best candidate's test MSE on that repetition (1 = optimal). Across 42 shifted comparison cells, IWCV with exact weights beat CV in 2, tied in 36, and was worse in 4. VC was competitive overall but was worse than CV in all six shifted Power Plant cells; therefore, the real-data results do not support VC as a universal winner. No fixed degree was safe across the synthetic and real-data settings. These are exploratory, cellwise bootstrap comparisons without multiplicity correction, not formal study-wide significance claims.

---

## 2. Research question and design

**Question.** How do training-set size and covariate-shift strength affect the ability of different model-selection criteria to choose a regression model with low prediction error on a shifted target distribution?

**Hypotheses (exploratory; formulated during the project, not pre-registered tests).**
- H1: importance-weighted CV has limited advantage over ordinary CV at small n, because the weights concentrate (small effective sample size).
- H2: more conservative complexity penalties (VC, BIC) lose less than CV under shift when the model family is misspecified.
- H3: no single fixed model complexity dominates across settings.

### 2.1 Synthetic setup

- Data: y = f(x) + noise. Training inputs x ~ N(0, 1); test inputs x ~ N(δ, 1), where δ is the shift strength (δ = 0 is a no-shift control).
- Importance weights are exact by construction: w(x) = N(x; δ, 1) / N(x; 0, 1).
- Candidates: polynomial regression, degrees 1–10 (Legendre basis for numerical stability; same function space as monomials).
- Training sizes n ∈ {20, 40, 80}; shifts δ ∈ {0, 0.5, 1.0}; 300 repetitions per (δ, n) cell; seed 0.
- Test set: 5,000 shifted points per δ level.

| Scenario | Target f(x) | Noise sd | Purpose |
|---|---|---|---|
| base | sin(1.5x) + 0.3x | 0.3 | not a polynomial → misspecified family |
| cubic | 0.3x³ − 0.5x | 0.3 | well specified at degree 3 |
| noisy | sin(1.5x) + 0.3x | 0.6 | same as base, double the noise |
| quintic | 0.05x⁵ − 0.3x³ + 0.5x | 0.3 | true degree 5; a low fixed degree should fail |

### 2.2 Criteria compared

| Name | Definition | Notes |
|---|---|---|
| AIC_add, BIC_add | R_emp + 2(d/n)σ² and R_emp + ln(n)(d/n)σ² | lecture's additive forms (slides 52–53); noise variance σ² **known** (gives them an advantage) |
| AIC_est, BIC_est | same forms with σ̂² = R_emp·n/(n−d) | noise **estimated** per model (slide 53); realistic |
| AIC, AICc, BIC | Gaussian-likelihood forms | extra baselines in the CSVs; not in the main tables |
| VC | R_emp · (1 − √(h/n − (h/n)·ln(h/n) + ln n /(2n)))₊⁻¹, h = degree + 1 | practical VC bound, Lecture Set 4 slide 35; formula checked against the slide |
| CV | 5-fold cross-validation MSE | |
| IWCV | 5-fold CV with validation losses multiplied by the exact importance weight | best case for IWCV |
| BESTFIX | the single fixed degree with the lowest median regret in each cell, chosen **in hindsight** | reference only; optimistic because it uses test-distribution information |

### 2.3 Outcome measures

- **Regret ratio** (primary; called "Error Ratio" in the teammate's literature review): MSE of the selected model on the shifted test set ÷ MSE of the best of the 10 candidates on the same repetition. Reported as the **median over repetitions** (errors are heavy-tailed because high-degree polynomials extrapolate badly, so means are not meaningful).
- **Paired comparisons:** for criteria A and B, the factor exp(median log-regret_A − median log-regret_B), with a 95% paired bootstrap interval over repetitions (2,000 resamples). Factor < 1 means A has lower regret. "A better / A worse" below means the interval excludes 1; otherwise "tie".
- **Kish effective sample size** of the importance weights: (Σw)² / Σw² ÷ n.
- Also stored in the raw files: absolute MSE, hit rate (chosen degree = best candidate; called "Selection Frequency" in the literature review), chosen degree.

### 2.4 Real-data design: finite-pool experiments

Each real-data experiment treats one dataset as a finite population. Training rows are sampled uniformly without replacement; the target distribution is the same pool tilted toward larger values of one selected input, using exp(λ·t), where t is that input's rank-based normal score. λ ∈ {0, 0.5, 1.0}; λ = 0 is the no-shift control. The recorded labels are unchanged. Importance weights are exact **relative to each finite pool**, not to an external real-world population. Target risk is the tilt-weighted MSE over pool rows not used for training. The same univariate polynomial models (degrees 1–10), sample sizes (n ∈ {20, 40, 80}), criteria, and 300 repetitions are used; known-noise AIC/BIC forms are omitted because real-data noise is unknown.

| Dataset | Pool size | Selected input → target | Scope note |
|---|---:|---|---|
| UCI Abalone | 4,177 | shell weight → rings | Existing real-data case; the relationship is near-linear. |
| UCI Airfoil Self-Noise | 1,503 | frequency → sound pressure level | Frequency has 21 distinct values; this is a single-feature case study, not a multivariate fit. |
| UCI Combined Cycle Power Plant | 9,568 | ambient temperature (AT) → electrical power output (PE) | The workbook has five shuffled sheets containing the same row population; Sheet1 was used once, not counted as five independent datasets. |

The two added predictor-target pairs were selected after inspecting the real-data diagnostics, so these results are exploratory rather than preregistered feature comparisons. In particular, they do not measure performance using all predictors in Airfoil or Power Plant. Power Plant's other inputs (V, AP, RH) and Airfoil's other inputs were not included.

UCI Concrete (age → strength) was examined earlier and rejected: the input has a handful of discrete ages, the tilt concentrates target mass on the 365-day mix, and the scatter at each age is dominated by other ingredients.

---

## 3. Results

### 3.1 Effective sample size of the importance weights

Synthetic (quintic run; same Gaussian shift in all scenarios):

| shift δ | n=20 | n=40 | n=80 |
|---|---|---|---|
| 0.00 | 1.00 | 1.00 | 1.00 |
| 0.50 | 0.80 | 0.79 | 0.79 |
| 1.00 | 0.49 | 0.45 | 0.42 |

Abalone (tilt):

| tilt λ | n=20 | n=40 | n=80 |
|---|---|---|---|
| 0.00 | 1.00 | 1.00 | 1.00 |
| 0.50 | 0.80 | 0.79 | 0.78 |
| 1.00 | 0.49 | 0.46 | 0.43 |

Additional real-data runs at λ = 1.00:

| dataset | n=20 | n=40 | n=80 |
|---|---|---|---|
| Airfoil frequency | 0.50 | 0.47 | 0.43 |
| Power Plant AT | 0.50 | 0.45 | 0.43 |

At strong shift (δ or λ = 1) the weights carry only about 42–50% of the nominal sample. This is consistent with the variance concern for IWCV, but the ESS pattern alone does not establish a causal mechanism.

### 3.2 Median regret ratio by setting

Columns are criteria; **BESTFIX** is the hindsight reference. Lower is better; 1.00 = best candidate.

#### base (misspecified, noise sd 0.3)

| cell | AIC_add | BIC_add | AIC_est | BIC_est | VC | CV | IWCV | BESTFIX |
|---|---|---|---|---|---|---|---|---|
| δ=0.0, n=20 | 1.72 | 1.37 | 6.90 | 2.54 | 1.31 | 1.51 | 1.51 | 1.01 |
| δ=0.0, n=40 | 2.09 | 1.56 | 2.32 | 1.79 | 1.54 | 1.71 | 1.71 | 1.16 |
| δ=0.0, n=80 | 1.71 | 1.42 | 1.62 | 1.43 | 1.45 | 1.55 | 1.55 | 1.05 |
| δ=0.5, n=20 | 3.12 | 1.96 | 13.67 | 4.46 | 1.91 | 1.92 | 1.86 | 1.45 |
| δ=0.5, n=40 | 2.82 | 1.92 | 3.68 | 2.11 | 1.89 | 2.03 | 2.02 | 1.48 |
| δ=0.5, n=80 | 2.54 | 1.80 | 3.04 | 1.87 | 1.84 | 1.95 | 1.92 | 1.20 |
| δ=1.0, n=20 | 7.45 | 5.22 | 29.57 | 8.74 | 5.05 | 4.56 | 3.97 | 1.52 |
| δ=1.0, n=40 | 6.82 | 4.26 | 11.04 | 4.90 | 4.13 | 3.66 | 3.24 | 1.71 |
| δ=1.0, n=80 | 6.14 | 4.21 | 7.15 | 4.16 | 4.03 | 4.22 | 4.25 | 2.00 |

#### cubic (well specified at degree 3)

| cell | AIC_add | BIC_add | AIC_est | BIC_est | VC | CV | IWCV | BESTFIX |
|---|---|---|---|---|---|---|---|---|
| δ=0.0, n=20 | 1.00 | 1.00 | 1.14 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| δ=0.0, n=40 | 1.00 | 1.00 | 1.02 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| δ=0.0, n=80 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| δ=0.5, n=20 | 1.00 | 1.00 | 1.34 | 1.03 | 1.00 | 1.02 | 1.02 | 1.00 |
| δ=0.5, n=40 | 1.00 | 1.00 | 1.03 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| δ=0.5, n=80 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.01 | 1.01 | 1.00 |
| δ=1.0, n=20 | 1.00 | 1.00 | 2.13 | 1.03 | 1.00 | 1.00 | 1.23 | 1.00 |
| δ=1.0, n=40 | 1.00 | 1.00 | 1.01 | 1.00 | 1.00 | 1.00 | 1.06 | 1.00 |
| δ=1.0, n=80 | 1.00 | 1.00 | 1.01 | 1.00 | 1.00 | 1.00 | 1.14 | 1.00 |

#### noisy (base target, noise sd 0.6)

| cell | AIC_add | BIC_add | AIC_est | BIC_est | VC | CV | IWCV | BESTFIX |
|---|---|---|---|---|---|---|---|---|
| δ=0.0, n=20 | 1.39 | 1.23 | 2.01 | 1.50 | 1.20 | 1.31 | 1.31 | 1.00 |
| δ=0.0, n=40 | 1.13 | 1.05 | 1.25 | 1.07 | 1.05 | 1.13 | 1.13 | 1.00 |
| δ=0.0, n=80 | 1.08 | 1.04 | 1.11 | 1.04 | 1.04 | 1.07 | 1.07 | 1.01 |
| δ=0.5, n=20 | 1.92 | 1.51 | 5.18 | 2.15 | 1.45 | 1.43 | 1.42 | 1.18 |
| δ=0.5, n=40 | 1.76 | 1.39 | 2.10 | 1.53 | 1.35 | 1.50 | 1.42 | 1.22 |
| δ=0.5, n=80 | 1.56 | 1.26 | 1.66 | 1.28 | 1.24 | 1.33 | 1.32 | 1.19 |
| δ=1.0, n=20 | 4.26 | 2.29 | 10.85 | 4.83 | 1.99 | 2.09 | 1.88 | 1.29 |
| δ=1.0, n=40 | 3.53 | 2.48 | 4.57 | 2.93 | 2.25 | 2.52 | 2.42 | 1.39 |
| δ=1.0, n=80 | 3.47 | 2.26 | 4.22 | 2.36 | 2.13 | 2.49 | 2.36 | 1.55 |

#### quintic (true degree 5)

| cell | AIC_add | BIC_add | AIC_est | BIC_est | VC | CV | IWCV | BESTFIX |
|---|---|---|---|---|---|---|---|---|
| δ=0.0, n=20 | 2.00 | 1.18 | 4.01 | 2.27 | 1.07 | 1.26 | 1.26 | 1.02 |
| δ=0.0, n=40 | 2.40 | 1.72 | 3.13 | 2.00 | 1.79 | 2.54 | 2.54 | 1.00 |
| δ=0.0, n=80 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.24 | 1.24 | 1.00 |
| δ=0.5, n=20 | 2.15 | 2.01 | 5.85 | 2.66 | 1.61 | 2.04 | 2.01 | 1.54 |
| δ=0.5, n=40 | 2.74 | 2.43 | 4.91 | 2.62 | 2.56 | 3.32 | 3.35 | 1.00 |
| δ=0.5, n=80 | 1.01 | 1.00 | 1.11 | 1.00 | 1.08 | 1.64 | 1.74 | 1.00 |
| δ=1.0, n=20 | 2.15 | 2.05 | 5.01 | 3.31 | 1.93 | 2.34 | 2.52 | 2.18 |
| δ=1.0, n=40 | 2.87 | 2.13 | 4.59 | 2.41 | 2.47 | 3.50 | 4.58 | 1.00 |
| δ=1.0, n=80 | 1.00 | 1.00 | 1.00 | 1.00 | 1.15 | 1.83 | 2.67 | 1.00 |

Median chosen degree at δ = 1.0 (quintic; true degree 5):

| n | AIC_add | BIC_add | AIC_est | BIC_est | VC | CV | IWCV |
|---|---|---|---|---|---|---|---|
| 20 | 3 | 2 | 4 | 3 | 1 | 2 | 2 |
| 40 | 5 | 3 | 5 | 4 | 2 | 3 | 3 |
| 80 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |

Hit rate (chosen degree = best candidate) at δ = 1.0 (quintic):

| n | AIC_add | BIC_add | AIC_est | BIC_est | VC | CV | IWCV |
|---|---|---|---|---|---|---|---|
| 20 | 0.20 | 0.18 | 0.15 | 0.16 | 0.20 | 0.15 | 0.12 |
| 40 | 0.25 | 0.25 | 0.21 | 0.25 | 0.22 | 0.14 | 0.13 |
| 80 | 0.55 | 0.53 | 0.52 | 0.54 | 0.48 | 0.39 | 0.38 |

#### abalone (real data; λ is the tilt strength)

| cell | BIC | AIC_est | BIC_est | VC | CV | IWCV | BESTFIX |
|---|---|---|---|---|---|---|---|
| λ=0.0, n=20 | 1.06 | 1.67 | 1.10 | 1.00 | 1.03 | 1.03 | 1.00 |
| λ=0.0, n=40 | 1.03 | 1.16 | 1.04 | 1.02 | 1.04 | 1.04 | 1.01 |
| λ=0.0, n=80 | 1.03 | 1.07 | 1.03 | 1.02 | 1.04 | 1.04 | 1.01 |
| λ=0.5, n=20 | 1.05 | 4.01 | 1.16 | 1.00 | 1.05 | 1.06 | 1.00 |
| λ=0.5, n=40 | 1.03 | 1.49 | 1.07 | 1.00 | 1.19 | 1.16 | 1.00 |
| λ=0.5, n=80 | 1.04 | 1.27 | 1.05 | 1.01 | 1.10 | 1.07 | 1.00 |
| λ=1.0, n=20 | 1.45 | 4.48 | 1.91 | 1.00 | 1.10 | 1.06 | 1.00 |
| λ=1.0, n=40 | 1.04 | 2.12 | 1.08 | 1.00 | 1.24 | 1.24 | 1.00 |
| λ=1.0, n=80 | 1.07 | 2.43 | 1.09 | 1.00 | 1.28 | 1.16 | 1.00 |

Median chosen degree at λ = 1.0 (abalone):

| n | BIC | AIC_est | BIC_est | VC | CV | IWCV |
|---|---|---|---|---|---|---|
| 20 | 2 | 2 | 2 | 1 | 2 | 1 |
| 40 | 1 | 2 | 1 | 1 | 2 | 2 |
| 80 | 1 | 3 | 1 | 1 | 2 | 2 |

Hit rate at λ = 1.0 (abalone):

| n | BIC | AIC_est | BIC_est | VC | CV | IWCV |
|---|---|---|---|---|---|---|
| 20 | 0.37 | 0.23 | 0.33 | 0.64 | 0.41 | 0.43 |
| 40 | 0.41 | 0.16 | 0.37 | 0.56 | 0.25 | 0.29 |
| 80 | 0.31 | 0.06 | 0.28 | 0.49 | 0.18 | 0.23 |

### 3.3 Paired comparisons (shifted cells: 6 per setting, 7 settings)

Each row counts, over the six shifted cells (δ or λ ∈ {0.5, 1.0} × n ∈ {20, 40, 80}), how many 95% intervals put A better than B, tie, or A worse. For base, cubic, and noisy the paired files come from the earlier run (which had no BESTFIX pairs).

#### base

| A | B | A better | tie | A worse |
|---|---|---|---|---|
| IWCV | CV | 0 | 6 | 0 |
| VC | CV | 0 | 6 | 0 |
| VC | IWCV | 0 | 4 | 2 |
| VC | BIC_add | 0 | 6 | 0 |
| VC | AIC_add | 6 | 0 | 0 |
| VC | BIC_est | 4 | 2 | 0 |
| VC | AIC_est | 6 | 0 | 0 |
| BIC_est | CV | 0 | 3 | 3 |

#### cubic

| A | B | A better | tie | A worse |
|---|---|---|---|---|
| IWCV | CV | 0 | 4 | 2 |
| VC | CV | 1 | 5 | 0 |
| VC | IWCV | 3 | 3 | 0 |
| VC | BIC_add | 0 | 6 | 0 |
| VC | AIC_add | 0 | 6 | 0 |
| VC | BIC_est | 0 | 6 | 0 |
| VC | AIC_est | 3 | 3 | 0 |
| BIC_est | CV | 1 | 5 | 0 |

#### noisy

| A | B | A better | tie | A worse |
|---|---|---|---|---|
| IWCV | CV | 1 | 5 | 0 |
| VC | CV | 3 | 3 | 0 |
| VC | IWCV | 0 | 6 | 0 |
| VC | BIC_add | 2 | 4 | 0 |
| VC | AIC_add | 6 | 0 | 0 |
| VC | BIC_est | 6 | 0 | 0 |
| VC | AIC_est | 6 | 0 | 0 |
| BIC_est | CV | 0 | 4 | 2 |

#### quintic

| A | B | A better | tie | A worse |
|---|---|---|---|---|
| IWCV | CV | 0 | 6 | 0 |
| VC | CV | 6 | 0 | 0 |
| VC | IWCV | 6 | 0 | 0 |
| VC | BIC_add | 1 | 5 | 0 |
| VC | AIC_add | 1 | 5 | 0 |
| VC | BIC_est | 2 | 4 | 0 |
| VC | AIC_est | 4 | 2 | 0 |
| BIC_est | CV | 4 | 0 | 2 |

#### abalone

| A | B | A better | tie | A worse |
|---|---|---|---|---|
| IWCV | CV | 0 | 6 | 0 |
| VC | CV | 6 | 0 | 0 |
| VC | IWCV | 6 | 0 | 0 |
| VC | BIC | 6 | 0 | 0 |
| VC | BIC_est | 6 | 0 | 0 |
| VC | AIC_est | 6 | 0 | 0 |
| BIC_est | CV | 4 | 1 | 1 |
| BIC | CV | 4 | 2 | 0 |

#### Across all seven settings (42 shifted cells)

| Comparison (A vs B) | A better | tie | A worse |
|---|---|---|---|
| IWCV vs CV | 2 | 36 | 4 |
| VC vs CV | 19 | 17 | 6 |
| VC vs IWCV | 16 | 18 | 8 |

By setting (counts are A better / tie / A worse):

| Comparison | base | cubic | noisy | quintic | abalone | airfoil | power plant |
|---|---|---|---|---|---|---|---|
| IWCV vs CV | 0/6/0 | 0/4/2 | 1/5/0 | 0/6/0 | 0/6/0 | 1/5/0 | 0/4/2 |
| VC vs CV | 0/6/0 | 1/5/0 | 3/3/0 | 6/0/0 | 6/0/0 | 3/3/0 | 0/0/6 |
| VC vs IWCV | 0/4/2 | 3/3/0 | 0/6/0 | 6/0/0 | 6/0/0 | 1/5/0 | 0/0/6 |

Each cell is A better / tie / A worse; the intervals are unadjusted paired-bootstrap 95% intervals. Cells share datasets and design choices, so they are not independent tests. Read these as exploratory patterns, not formal study-wide significance.

### 3.4 Fixed-degree baselines

Median regret of *always* using degree d (columns), by cell. The cell label is (shift, n).

#### base

| cell | deg 1 | deg 2 | deg 3 | deg 4 | deg 5 | deg 6 |
|---|---|---|---|---|---|---|
| 0.0, 20 | 1.52 | 2.09 | 1.01 | 2.41 | 8.26 | 149.12 |
| 0.0, 40 | 2.02 | 2.41 | 1.16 | 1.90 | 1.37 | 10.45 |
| 0.0, 80 | 2.46 | 2.82 | 1.35 | 1.84 | 1.05 | 2.70 |
| 0.5, 20 | 1.45 | 1.76 | 1.53 | 2.32 | 14.43 | 258.80 |
| 0.5, 40 | 1.75 | 1.86 | 1.48 | 1.70 | 2.54 | 14.94 |
| 0.5, 80 | 2.38 | 2.49 | 1.65 | 1.92 | 1.20 | 4.19 |
| 1.0, 20 | 1.52 | 1.90 | 3.88 | 5.60 | 42.95 | 1,079 |
| 1.0, 40 | 1.71 | 1.81 | 3.06 | 2.86 | 5.47 | 54.77 |
| 1.0, 80 | 2.00 | 2.19 | 2.73 | 2.59 | 3.41 | 8.65 |

#### cubic

| cell | deg 1 | deg 2 | deg 3 | deg 4 | deg 5 | deg 6 |
|---|---|---|---|---|---|---|
| 0.0, 20 | 5.68 | 6.73 | 1.00 | 1.64 | 12.55 | 238.59 |
| 0.0, 40 | 6.44 | 7.18 | 1.00 | 1.22 | 2.65 | 20.06 |
| 0.0, 80 | 6.81 | 7.29 | 1.00 | 1.03 | 1.20 | 2.22 |
| 0.5, 20 | 9.05 | 8.31 | 1.00 | 1.82 | 13.05 | 251.42 |
| 0.5, 40 | 10.49 | 10.75 | 1.00 | 1.19 | 2.95 | 21.97 |
| 0.5, 80 | 10.98 | 10.52 | 1.00 | 1.05 | 1.25 | 2.67 |
| 1.0, 20 | 21.91 | 21.16 | 1.00 | 4.31 | 89.02 | 3,340 |
| 1.0, 40 | 31.61 | 28.16 | 1.00 | 1.86 | 20.66 | 421.73 |
| 1.0, 80 | 37.09 | 37.55 | 1.00 | 1.23 | 4.20 | 55.84 |

#### noisy

| cell | deg 1 | deg 2 | deg 3 | deg 4 | deg 5 | deg 6 |
|---|---|---|---|---|---|---|
| 0.0, 20 | 1.22 | 1.49 | 1.00 | 1.66 | 6.60 | 101.82 |
| 0.0, 40 | 1.47 | 1.58 | 1.00 | 1.18 | 1.31 | 4.47 |
| 0.0, 80 | 1.55 | 1.59 | 1.03 | 1.12 | 1.01 | 1.27 |
| 0.5, 20 | 1.26 | 1.43 | 1.18 | 3.63 | 21.47 | 475.73 |
| 0.5, 40 | 1.45 | 1.48 | 1.22 | 1.47 | 2.92 | 28.25 |
| 0.5, 80 | 1.61 | 1.60 | 1.19 | 1.22 | 1.29 | 2.92 |
| 1.0, 20 | 1.29 | 1.32 | 2.42 | 7.22 | 118.22 | 3,048 |
| 1.0, 40 | 1.39 | 1.41 | 1.99 | 3.11 | 8.07 | 114.82 |
| 1.0, 80 | 1.61 | 1.55 | 1.96 | 1.79 | 3.03 | 14.46 |

#### quintic

| cell | deg 1 | deg 2 | deg 3 | deg 4 | deg 5 | deg 6 |
|---|---|---|---|---|---|---|
| 0.0, 20 | 1.02 | 1.09 | 1.51 | 3.40 | 2.93 | 99.85 |
| 0.0, 40 | 2.41 | 2.52 | 2.52 | 4.48 | 1.00 | 11.49 |
| 0.0, 80 | 8.83 | 9.26 | 7.28 | 9.18 | 1.00 | 2.76 |
| 0.5, 20 | 1.54 | 1.60 | 2.25 | 2.69 | 4.12 | 83.80 |
| 0.5, 40 | 4.94 | 5.13 | 5.03 | 5.06 | 1.00 | 7.15 |
| 0.5, 80 | 11.51 | 11.50 | 8.14 | 7.50 | 1.00 | 2.38 |
| 1.0, 20 | 2.23 | 2.18 | 2.70 | 3.42 | 2.55 | 90.79 |
| 1.0, 40 | 7.61 | 7.41 | 6.96 | 7.52 | 1.00 | 19.65 |
| 1.0, 80 | 34.58 | 35.74 | 26.24 | 20.78 | 1.00 | 4.68 |

#### abalone

| cell | deg 1 | deg 2 | deg 3 | deg 4 | deg 5 | deg 6 |
|---|---|---|---|---|---|---|
| 0.0, 20 | 1.00 | 1.06 | 1.47 | 10.05 | 348.74 | 10,446 |
| 0.0, 40 | 1.01 | 1.02 | 1.09 | 2.45 | 40.50 | 804.37 |
| 0.0, 80 | 1.02 | 1.01 | 1.03 | 1.43 | 5.57 | 92.53 |
| 0.5, 20 | 1.00 | 1.16 | 2.87 | 32.53 | 1,161 | 48,841 |
| 0.5, 40 | 1.00 | 1.09 | 1.39 | 7.63 | 153.83 | 4,033 |
| 0.5, 80 | 1.00 | 1.03 | 1.13 | 2.04 | 17.91 | 297.23 |
| 1.0, 20 | 1.00 | 1.57 | 4.91 | 107.75 | 5,472 | 251,817 |
| 1.0, 40 | 1.00 | 1.20 | 1.97 | 21.82 | 364.92 | 9,538 |
| 1.0, 80 | 1.00 | 1.09 | 1.54 | 5.91 | 74.06 | 1,051 |

For the four synthetic scenarios and Abalone, best criterion versus the hindsight-best fixed degree (BESTFIX):

- base — best criterion beats BESTFIX in 0 of 9 cells; cubic — 0 of 9; noisy — 0 of 9; quintic — 1 of 9 (only at δ = 1.0, n = 20, where VC has 1.93 against BESTFIX's 2.18); abalone — 0 of 9. The added Airfoil and Power Plant strong-shift comparisons are summarized in Section 3.5.
- Under strong shift in **base** and **noisy**, the best fixed degree is 1 or 2, and a fixed degree 2 beats every criterion (e.g. noisy, δ = 1.0: degree 2 gives regret 1.32 / 1.41 / 1.55 for n = 20 / 40 / 80, against 1.88 / 2.25 / 2.13 for the best criterion).
- But a fixed degree 2 fails badly where more complexity is needed: **cubic**, δ = 1.0: regret 21 / 28 / 38 for n = 20 / 40 / 80; **quintic**, n = 80, δ = 1.0: 36 (degree 2) and 26 (degree 3).
- Caveat on design: the base and noisy targets are roughly cubic over the training range, so a fixed degree 3 looked artificially safe in the first three scenarios. The quintic scenario was added to remove that bias.

### 3.5 Added real-data results: Airfoil and Power Plant

Median regret ratio at the strongest tilt (λ = 1.0); values are in n = 20 / 40 / 80 order. BESTFIX is the hindsight-selected fixed-degree reference, not a deployable method.

| Dataset (input → target) | VC | CV | IWCV | BESTFIX |
|---|---|---|---|---|
| Airfoil: frequency → sound pressure level | 1.00 / 1.04 / 1.04 | 1.00 / 1.07 / 1.09 | 1.00 / 1.07 / 1.06 | 1.00 / 1.00 / 1.01 |
| Power Plant: AT → PE | 1.30 / 1.30 / 1.18 | 1.22 / 1.09 / 1.05 | 1.22 / 1.11 / 1.08 | 1.01 / 1.01 / 1.00 |

Paired comparisons over the six shifted cells in each dataset (A better / tie / A worse):

| Dataset | VC vs CV | IWCV vs CV | VC vs IWCV | VC vs BESTFIX |
|---|---|---|---|---|
| Airfoil | 3 / 3 / 0 | 1 / 5 / 0 | 1 / 5 / 0 | 0 / 3 / 3 |
| Power Plant | 0 / 0 / 6 | 0 / 4 / 2 | 0 / 0 / 6 | 0 / 0 / 6 |

At λ = 1.0, the best fixed degrees for Airfoil were 1 / 1 / 2 at n = 20 / 40 / 80; CV and IWCV selected median degrees 1 / 1 / 2. For Power Plant, the best fixed degrees were 2 / 3 / 3; CV and IWCV selected median degrees 2 / 3 / 3, while VC selected 1 / 1 / 2. This is consistent with VC's larger regret there, but does not establish a general mechanism.

The Power Plant workbook contains five shuffled copies of the same pool; only one copy was used. The Airfoil frequency feature has 21 unique values, so the Airfoil result should be read as a discrete-feature univariate case study.

---

## 4. Findings

### 4.1 Supported by the data

1. **IWCV (exact weights) did not reliably beat CV.** Across 42 shifted cells, IWCV was better in 2, tied in 36, and worse in 4. At δ or λ = 1.0 the weights carry less than half the nominal sample.
2. **VC's comparison with CV depends on the setting.** Across 42 shifted cells, VC was better in 19, tied in 17, and worse in 6. All six losses were in the Power Plant univariate run; VC was better in all six Abalone cells and in three of six Airfoil cells. This does not support a universal VC advantage.
3. **VC vs. IWCV is also setting dependent:** across 42 shifted cells, VC was better in 16, tied in 18, and worse in 8. All six Power Plant comparisons favored IWCV over VC; the intervals are unadjusted.
4. **VC is competitive with BIC that knows the true noise** (ties in 21 of 24 shifted cells in base, cubic, noisy, and quintic; better in 3). Against AIC with known noise, VC is better in all 12 shifted cells of base and noisy, and ties in cubic and mostly in quintic.
5. **Estimating the noise from the same small sample hurts AIC/BIC** at small n (e.g. base, δ = 1.0, n = 20: AIC_est 29.6 and BIC_est 8.7 against VC 5.1).
6. **No fixed degree is safe across settings** (Section 3.4). Selection can avoid committing to one complexity, but it does not guarantee low regret or beat the hindsight reference. In the tested scenarios, some fixed low degrees fail by an order of magnitude when more complexity is needed.
7. **Conservative criteria pay off when the truth is simple or n is small; they lag when complexity is needed.** Quintic, n = 40: at δ = 1.0 VC's median chosen degree is 2 against the true degree 5 (VC regret across shifts 1.8–2.6); by n = 80 VC picks 5 (regret 1.00–1.15).
8. **Real-data results differ across the three univariate cases.** On Abalone, VC matched the hindsight-best degree-1 model (median regret 1.00–1.02) and beat CV and IWCV in all six shifted cells. On Airfoil, VC was close to CV and IWCV; it beat CV in three shifted cells and tied in three. On Power Plant, CV and IWCV were closer to the hindsight-best degrees (2 / 3 / 3 at n = 20 / 40 / 80); VC selected lower median degrees (1 / 1 / 2) and had higher regret than CV in all six shifted cells. These results are specific to the selected single input for each dataset.

### 4.2 Not supported / do not claim

- That VC is best in general or consistently wins on real data. The Power Plant results show the opposite comparison against CV for the selected input.
- That IWCV is useless: only exact weights, Gaussian/tilt shifts, and polynomial models were tested; estimated weights were not.
- Any **mechanism** for why VC wins (e.g. "its rigidity acts as a regularizer") — not tested.
- That the results hold for kNN, SVM, other model families, higher-dimensional inputs, or other shift types.
- That model selection under distribution shift is "underexplored" in general (related work exists, e.g. OOD performance prediction). Claim only the specific gap in Section 7.
- Formal significance across the whole study (many dependent cells, no correction); the paired intervals are exploratory.

---

## 5. Decisions log

| Decision | Reason |
|---|---|
| Dropped the original topic (probability calibration under feature shift on UCI credit default) | replication-level gap, weak course link, ambiguous "feature shift" terminology, shift construction changed x but kept labels |
| Dropped the original "VC/AIC/BIC vs. CV on polynomials and kNN" proposal | Cherkassky & Ma (2003) already compare SRM/VC with AIC/BIC including kNN |
| Narrowed to polynomial degree selection only (no kNN, no ridge) | VC dimension for kNN needs an approximation; ridge complexity ambiguous |
| Used the lecture's additive AIC/BIC (known and estimated noise) | matches Lecture Set 4 and Cherkassky & Ma; likelihood forms kept as extra baselines |
| Added BESTFIX and the quintic scenario | to test whether selection beats a simple fixed choice, and to remove a design bias toward low degrees |
| Used Abalone, Airfoil, and Power Plant as real-data case studies; retained Concrete (age) as a rejected candidate | Adds distinct univariate relationships while keeping the original model and complexity definition |
| Used one input per added dataset (Airfoil frequency; Power Plant AT) | Preserves comparability with the single-input polynomial experiment; these exploratory choices do not evaluate all predictors |
| Used only Sheet1 of the Power Plant workbook | The five sheets contain the same pool in different orders, not independent datasets |
| Summarized with medians and paired bootstrap intervals | errors are heavy-tailed |
| Reviewed the teammate's literature review against the papers (Cherkassky & Ma, Sugiyama & Müller, Kouw et al.) | found the AWSRM mislabel, leftover citation markers, and over-strong "underexplored" and "lack of guidelines" claims; fixed in Section 7 |

---

## 6. Limitations

- **Synthetic design choices:** target functions, noise levels, Gaussian shifts, and exact weights are mine. The first three scenarios are all roughly low-degree; the quintic scenario covers the opposite case only partly (n ≥ 40 needed to see the degree).
- **BESTFIX is optimistic** (chosen using test-distribution regret on the same repetitions). It is a reference, not a competitor.
- **Known-noise AIC/BIC have extra information** the other criteria lack.
- **Shift-aware information criteria were not tested.** Ordinary AIC/BIC ignore the importance weights; importance-weighted AIC-type estimators exist (Sugiyama & Müller 2005; Shimodaira 2000 for likelihood weighting) and are a natural extension.
- **Real data:** three selected single-input case studies, not multivariate modeling; finite-pool weights are exact only relative to each pool; observed-label noise remains in the regret ratio and compresses ratios toward 1. Airfoil frequency has only 21 distinct values. Input selection for Airfoil and Power Plant followed exploratory diagnostics, not a preregistered protocol.
- **Statistics:** 95% intervals without multiplicity correction; cells are not independent; medians describe typical, not mean, behavior.
- **Heavy tails:** high-degree polynomials explode in the tail (abalone fixed degree 6 has regret in the thousands), which is part of the phenomenon but dominates means.
- **Reproducibility:** fixed seed 0; the base/cubic/noisy numbers were reproduced exactly between two script versions. Power Plant uses one of five shuffled copies of the same pool.

---

## 7. Literature status

**Verification key:** **V** = checked against the paper's page or abstract (or, for #5, read in full); **L** = citation seen in another paper's reference list or in a listing; **T** = taken from the teammate's literature review, not independently checked; **R** = still to be read in full before it is cited on a slide.

| # | Reference | Role in our project | Status |
|---|---|---|---|
| 1 | Cherkassky & Ma (2003), "Comparison of model selection for regression", *Neural Computation* 15, 1691–1714 (doi:10.1162/089976603321891864) | VC/SRM vs. AIC/BIC for linear, subset-selection, and kNN regression on i.i.d. data; abstract: SRM consistently outperforms AIC for all data sets, SRM and BIC similar; proposes a practical complexity estimate for kNN | V (abstract); R |
| 2 | Hastie, Tibshirani & Friedman (2001), *The Elements of Statistical Learning* | the book whose comparison (claiming SRM performs poorly) Cherkassky & Ma re-examine | V (via #1's abstract) |
| 3 | Sugiyama & Müller (2005), "Model selection under covariate shift", ICANN 2005, LNCS 3697, pp. 235–240 (doi:10.1007/11550907_37) | alternative generalization-error estimator under covariate shift; unbiased if the target function is in the model, asymptotically unbiased otherwise; compares favorably to CV in extrapolation. **This is not AWSRM.** | V (abstract; full text paywalled); the density-ratio weighting detail is T |
| 4 | Sugiyama, Krauledat & Müller (2007), "Covariate shift adaptation by importance weighted cross validation", *JMLR* 8, 985–1005 | IWCV: unbiased under covariate shift given the weights | L; claim that its advantage grows with shift is T; R |
| 5 | Kouw, Krijthe & Loog, "Robust importance-weighted cross-validation under sample selection bias" (arXiv 1710.06514; year and venue to confirm, teammate lists 2019) | IWCV's sampling variance grows with the variance of the weights; control variate for robustness. **Setting differs from ours:** classification, regularization-parameter selection, *estimated* weights, synthetic + Ozone data | V (read) |
| 6 | Kouw & Loog (2018), "Effects of sampling skewness of the importance-weighted risk estimator on model selection", ICPR 2018, pp. 1468–1473 | importance weights scale sampling variance and skewness; suboptimal hyperparameters when large weights are likely | L (reference list of #5); R |
| 7 | Kouw & Loog, "On regularization parameter estimation under covariate shift" (arXiv 1608.00250) | importance weights can explode in small samples | L; R |
| 8 | Chen & Yang (2019), "Tailoring density ratio weight for covariate shift adaptation" (AWSRM), *Neurocomputing* 333:135–144 | learning under shift: adaptively weighted structural risk for *training*; does not compare selection criteria (abstract level) | L; **R, not read** |
| 9 | Shimodaira (2000), "Improving predictive inference under covariate shift by weighting the log-likelihood function", *J. Statistical Planning and Inference* 90(2):227–244 | likelihood weighting under covariate shift; cited in #3. Shift-aware information-criterion variants may stem from here (we did not read it) | L; R |
| 10 | "Model selection via the VC dimension", *JMLR* 20 (2019) | VC-dimension estimator for regression model selection, compared with other techniques | L (title/abstract level); **authors unverified** |
| 11 | "Model selection by resampling penalization" (arXiv 0906.3124) | notes that VC-based penalties are very pessimistic | L; **authors/year unverified** |
| 12 | Zhou et al., "Domain generalization: a survey" (TPAMI 2022; arXiv 2103.02503) | context: robust learning for unseen domains | T |
| 13 | Yu et al., "A survey on evaluation of out-of-distribution generalization" (arXiv 2403.01874, 2024) | context: OOD evaluation, including performance prediction | T |
| 14–16 | Sinha, Namkoong & Duchi (2018), DRO (arXiv 1710.10571); Arjovsky et al. (2019), IRM (arXiv 1907.02893); Lipton, Wang & Smola (2018), label shift (arXiv 1802.03916) | backup context only | T |
| 17 | Sugiyama et al. (2008), direct importance estimation (KLIEP) | weight estimation; the reference list in #5 shows the NIPS 2008 version, "Direct importance estimation with model selection and its application to covariate shift adaptation"; the teammate lists a journal version. Decide which to cite | L / T |
| 18 | Huang, Smola, Gretton, Borgwardt & Schölkopf (2007), "Correcting sample selection bias by unlabeled data", NIPS | kernel mean matching; author order as in #5's reference list. The teammate's link points to a different Gretton chapter, so fix it | L / T |
| 19 | Cherkassky, Lecture Set 4 | slide 35 (practical VC bound); slides 52–53 (AIC/BIC forms, noise estimation) | V (read) |

**Do not cite** the Kouw & Loog 2018 *survey* of domain adaptation (arXiv 1812.11806): it is a different paper and tests no model-selection criteria.

**Corrections applied after reviewing the teammate's literature review**
- Section 6 of that review (labeled "AWSRM") describes #3 (Sugiyama & Müller 2005); AWSRM is #8. The phrase "2005 AWSRM-style framework" must not be used.
- Remove the leftover AI citation markers and the duplicated template and broken URL in that document.
- Do **not** claim that model selection under distribution shift is "underexplored" in general: the two surveys do not say so, and OOD evaluation work includes performance prediction. Claim only the specific gap below.
- Use our terms: *regret ratio* (called "Error Ratio" in the review) and *hit rate* (called "Selection Frequency").
- Update the review's Q&A: with exact weights, IWCV did **not** reliably beat CV; VC's comparison with CV varies by setting, including the Power Plant case.
- Add what the review lacks: AWSRM (#8), shift-aware information-criterion variants (#3, #9; not tested here), and CV-vs-bound comparisons (#10).

**Gap statement (use this wording; keep "we found no").**
Prior work compares VC-based SRM with AIC and BIC for i.i.d. regression (Cherkassky & Ma, 2003). Separately, work on covariate shift develops shift-aware validation and generalization-error estimators (Sugiyama & Müller, 2005; Sugiyama et al., 2007) and documents the small-sample variance problems of importance weighting (Kouw & Loog, 2018; Kouw, Krijthe & Loog). We found no controlled comparison that places VC penalization alongside AIC/BIC and CV/IWCV across training size and shift strength. AWSRM (Chen & Yang, 2019) addresses learning under shift rather than choosing between selection criteria. Shift-aware information-criterion variants exist and were not tested here. *(Searches were limited; absence of results is not proof of absence.)*

---

## 8. Reproducibility

| File | Role |
|---|---|
| `model_selection_experiment_v4.py` | final synthetic experiment (all criteria, BESTFIX, scenarios base/cubic/noisy/quintic, bootstrap intervals, figures) |
| `real_data_experiment.py` | real-data runner (tilted-pool shift); imports the v4 script |
| `pilot_model_selection.py`, `model_selection_experiment.py`, `model_selection_experiment_v3.py` | earlier versions (kept for history; v3/v4 reproduce the same base/cubic/noisy numbers) |

Commands (from the folder with the scripts; defaults: 300 repetitions, seed 0):

```
python model_selection_experiment_v4.py --scenario all --reps 300 --out results_v4
python real_data_experiment.py --uci 1 --x shell --y rings --reps 300 --name abalone_shell
python real_data_experiment.py --data data/airfoil_self_noise.dat --x frequency --y sound_pressure_level --reps 300 --seed 0 --name airfoil_frequency --out results_real
python real_data_experiment.py --data data/Folds5x2_pp.xlsx --x AT --y PE --reps 300 --seed 0 --name powerplant_AT --out results_real
```

Requirements: Python 3.9+, `numpy`, `pandas`, `matplotlib`; for the real-data runner also `ucimlrepo` (internet) or a local CSV/Excel file via `--data`.
For Airfoil, the runner reads the whitespace-delimited `.dat` file directly and assigns the standard column names. The Power Plant `.xlsx` reader uses the first sheet; all five sheets contain the same rows in different orders.

Outputs per setting: `summary.csv`, `median_ci.csv`, `paired_vs_baselines.csv`, `fixed_degree_table.csv`, `ess.csv`, `raw.csv`, `diagnostic.png`, and two figures (`fig_regret_vs_shift.png`, `fig_ess.png`). The added real-data outputs are under `results_real/airfoil_frequency/` and `results_real/powerplant_AT/`.

---

## 9. Final-report and presentation handoff

1. Use the three-dataset comparison as a **scope-limited real-data result**: the experiments use one selected predictor per dataset, not all available predictors.
2. For the main real-data figure/table, compare VC, CV, and IWCV at λ = 1.0 across Abalone, Airfoil, and Power Plant; keep the per-dataset `paired_vs_baselines.csv` tables available for QA.
3. State that the shifts are constructed finite-pool tilts and the weights are exact only relative to the sampled pool.
4. Describe paired intervals as unadjusted exploratory comparisons; do not claim formal significance across all cells or a universally best criterion.
5. Before citing literature on slides, finish the verification items marked **R** in Section 7 and use the specific-gap wording there.
6. Use consistent terminology throughout: *regret ratio*, *hit rate*, *BESTFIX (hindsight reference)*, and *covariate shift*.
