# Slide Contents — Model Selection Under Covariate Shift (final)

**Course:** Predictive Learning from Data — final research project (group of three)
**Format:** 12-minute presentation + 3-minute QA.
**Source of numbers:** the final report (`final_report/Final_Report_Model_Selection_Under_Covariate_Shift.docx`) and the result CSVs it is built from. If a number differs anywhere, the CSVs win.
**This file** says what goes *on* each slide. What to *say* is in `Final_Presenter_Notes.md`.
**Updated:** 2026-12-08, to match the final report.

## What changed since the midterm deck

The midterm deck said VC did well and IWCV did not help. The final analysis adds three findings, and the talk is now built around them:

1. **VC's advantage is not about shift.** VC already beats CV *with no shift* in 12 of 21 conditions. Its edge comes from small-sample complexity control. Do not present VC as "robust to shift".
2. **IWCV's cost is in the tail.** Its median regret is about the same as CV's, but its 90th-percentile regret is higher in 32 of 42 shifted conditions.
3. **One mechanism explains VC's wins and losses.** Its penalty is very steep at small n, so it rarely picks extrapolating degrees (good) and sometimes underfits (Power Plant).

H2 is now reported as *partly supported, stated reason not supported*. AWSRM (Chen & Yang) is no longer cited, because nobody has read it and the report does not cite it.

## How the slides map to the guideline

| Guideline section | Slides | Time |
|---|---|---|
| 1. Title / topic | 1 | 0:20 |
| 2. Research problem / justification | 2–3 | 1:45 |
| 3. Gap in the literature | 4 | 1:00 |
| 4. Aim, question, hypotheses | 5 | 0:50 |
| 5. Method and methodology (incl. resources, ethics) | 6–8 | 2:40 |
| Results | 9–11 | 3:30 |
| 6. Summary / conclusions | 12 | 1:00 |
| **Total** | **12 slides** | **≈ 11:05** (≈ 55 s buffer) |

## Before you build: checklist

- [ ] **Re-export the figures at slide size.** The report figures in `final_report/figures/` are drawn for print (7–8 pt text). For slides, rerun them with larger fonts or make the simplified versions listed under each slide's *Visual*.
- [ ] **Keep each criterion's color the same on every slide:** VC blue `#257de0`, CV orange `#f47230`, IWCV aqua `#00b894`, BESTFIX gray `#6b6b6b` (dashed). These match the report.
- [ ] **Read before presenting:** Sugiyama et al. (2007), Kouw & Loog (2018), Shimodaira (2000). Confirm the venue and year for Kouw, Krijthe & Loog (the report uses MLSP 2019). See Backup G.
- [ ] Keep each slide to ≤ 6 short bullets, or one figure plus 2–3 bullets.
- [ ] Decide who presents which slides (a suggested split is in the presenter notes).
- [ ] Rehearse with a timer; cut text, not time.

---

# MAIN SLIDES

## Slide 1 — Title *(0:20)*

**On the slide**

- **Which Model-Selection Criterion Survives Covariate Shift?**
- Small-sample polynomial degree selection with AIC, BIC, VC penalization, CV, and IWCV
- Rackhel Fernando · Chen, Yung Yan · Chen, Kuan Chan
- Predictive Learning from Data, final presentation, [date]

---

## Slide 2 — The problem *(1:00)*

**On the slide**

- Models are trained on one input distribution and used on another.
- **Covariate shift:** p(x) changes, p(y | x) stays the same.
- The best model doesn't change, but **which errors matter** does: regions that are rare in training become common at deployment.
- Choosing model **complexity** from a small sample is already hard.
- **Question:** which selection criterion still picks a good model when the inputs shift?

**Visual:** Figure 1(b) from the report (training density N(0,1) against target N(δ,1)), drawn larger. Optionally add Figure 1(a) to show the high-degree curves diverging on the right.

---

## Slide 3 — The criteria we compare *(0:45)*

**On the slide** (table)

| Criterion | What it scores | Sees the shift? |
|---|---|---|
| AIC / AICc / BIC | training error + penalty on parameter count | No |
| VC penalization | training error × factor from the VC bound | No |
| CV (5-fold) | held-out error on training-like data | No |
| IWCV (5-fold) | held-out error × importance weight w(x) = p_target(x) / p_train(x) | **Yes** (we give it the exact weights) |

- Only IWCV is designed for shift, and it is unbiased when the weights are right.

---

## Slide 4 — What is known, and the gap *(1:00)*

**On the slide**

- **i.i.d. data:** Cherkassky & Ma (2003): VC-based selection better than AIC, comparable to BIC.
- **Under covariate shift:** Shimodaira (2000) weights the likelihood; Sugiyama & Müller (2005) and Sugiyama et al. (2007, IWCV) correct the error estimate with importance weights.
- **Small samples:** Kouw & Loog (2018); Kouw, Krijthe & Loog (2019): weights inflate the variance of the estimate.
- **Gap:** we found no controlled comparison of VC, AIC/BIC, CV, and IWCV across **sample size** and **shift strength**.
- **Contribution:** a controlled benchmark with a no-shift control in every setting, plus three real-data case studies.

*Small print: "Our search was limited; absence of results is not proof of absence."*

---

## Slide 5 — Aim, question, hypotheses *(0:50)*

**On the slide**

- **Aim:** compare how well criteria choose polynomial complexity under covariate shift with small samples.
- **Research question:** how do training size and shift strength affect each criterion's ability to pick a model with low *target* error?
- **Exploratory hypotheses** (formulated during the project, not pre-registered):
  - **H1:** IWCV has limited advantage over CV at small n.
  - **H2:** conservative penalties (VC, BIC) lose less than CV under shift when the model family is misspecified.
  - **H3:** no single fixed degree works in all settings.

---

## Slide 6 — Design: synthetic study *(0:50)*

**On the slide**

- Train x ~ N(0, 1); target x ~ N(δ, 1); **δ ∈ {0, 0.5, 1}** (0 = no-shift control)
- Candidates: polynomial degree **1–10**, least squares
- **n ∈ {20, 40, 80}**, **300 repetitions** per condition, seed 0
- Exact weights: w(x) = exp(δx − δ²/2)

| Setting | f(x) | Noise SD | Role |
|---|---|---|---|
| Base | sin(1.5x) + 0.3x | 0.3 | outside the polynomial family |
| Noisy | same as Base | 0.6 | high noise |
| Cubic | 0.3x³ − 0.5x | 0.3 | true degree 3 |
| Quintic | 0.05x⁵ − 0.3x³ + 0.5x | 0.3 | true degree 5 |

**Visual:** Figure 1(a), or the table alone if space is tight.

---

## Slide 7 — Design: real data, resources, ethics *(0:55)*

**On the slide**

- **Three UCI case studies, one input each:** Abalone (4,177 rows; shell weight → rings), Airfoil (1,503; frequency → sound level), Power Plant (9,568; temperature → output)
- **Shift:** tilt each pool toward larger inputs, q_i ∝ exp(λ·t_i), **λ ∈ {0, 0.5, 1}**; labels stay real; weights exact *relative to the pool*
- **Total:** 7 settings × 9 conditions = **63 conditions** (42 shifted)
- **Resources:** laptop, Python (NumPy, pandas, Matplotlib), public data, team of three
- **Ethics:** public, non-personal measurements; no human participants; no approval needed
- **Reproducibility:** fixed seed; every output saved as CSV; report figures and tables are generated from those files

---

## Slide 8 — How we score a criterion *(0:55)*

**On the slide**

- **Regret ratio** = target error of the chosen degree ÷ target error of the best of the 10 degrees *on the same sample* (1 = perfect)
- Reported as the **median** over 300 repetitions, **plus the 90th percentile** (how bad the bad cases get)
- **Paired bootstrap 95% intervals** → each comparison is *better / inconclusive / worse* (unadjusted; read them as patterns)
- **Kish effective sample size** of the weights → how many points the weighted score really uses
- **BESTFIX:** best fixed degree chosen *in hindsight*. A reference, not a usable method

---

## Slide 9 — Result 1: shift raises regret for every criterion *(0:55)*

**On the slide**

- No shift: VC and CV within **1.8×** of the best degree in almost every condition
- Strong shift, Base, n = 20: CV regret **1.51 → 4.56**; Noisy **1.31 → 2.09**
- Exception: Cubic (true model in the family) stays at **1.00**
- Under strong shift a **fixed degree 1 or 2 beats every criterion** in Base and Noisy, but fixed degree 2 has regret **21–38** in Cubic → **no safe fixed degree (H3 ✔)**

**Visual:** a slide-sized version of report Figure 2 with **only the n = 40 row** (7 small panels: VC, CV, IWCV, BESTFIX against shift). Keep the full 3-row figure for Backup.

---

## Slide 10 — Result 2: exact weights don't rescue CV, they fatten the tail *(1:05)*

**On the slide**

- **IWCV vs CV, 42 shifted conditions:** **2 better · 36 inconclusive · 4 worse**
- But IWCV's **90th-percentile regret is higher in 32 of 42** conditions (median factor 1.38)
- Example, Cubic, δ = 1, n = 80: medians ≈ 1 for both; 90th percentile **20.7 (CV)** vs **1,228 (IWCV)**
  - IWCV picks degree ≥ 6 in **19%** of runs, CV in 9%, VC never
- Why: at strong shift the weights keep only **42–51%** of the sample, and the biggest weights sit where high-degree fits diverge → **H1 ✔**

**Visual:** report Figure 5 (IWCV vs CV 90th-percentile scatter). Optionally show the top two bars of Figure 3 beside it.

---

## Slide 11 — Result 3: VC wins, but not because of shift *(1:30)*

**On the slide**

- **VC vs CV:** shifted **19 better · 17 inconclusive · 6 worse**; **no shift: 12 better · 7 · 2**. The advantage is already there without shift.
- No VC gain in misspecified Base (6 of 6 inconclusive) → **H2: partly; stated reason not supported**
- **Mechanism:** the VC penalty is steep at small n (×2.75 for a line, ×42.7 for degree 10 at n = 20), so VC almost never picks an extrapolating degree
  - Quintic n = 80: all three have median degree 5, yet regret is **1.15 (VC) · 1.83 (CV) · 2.67 (IWCV)**
- **Same mechanism, failure case:** Power Plant needs degree 2–3; VC picks degree 1 in 47% of runs → loses all 6 shifted comparisons (VC 1.30 / 1.29 / 1.18 vs CV 1.22 / 1.09 / 1.05)

**Visual:** report Figure 4, Quintic and Power Plant panels only (selected-degree distributions against the best degree). Optionally add Figure 3's VC-vs-CV bars (no shift vs shifted) as a small inset.

---

## Slide 12 — Conclusions and limitations *(1:00)*

**On the slide**

- **H1 ✔** IWCV rarely changes the median (6 of 42) and makes the worst cases worse
- **H2 ~** VC is the most often preferred criterion, but its edge is small-sample complexity control, not shift robustness, and it underfits when moderate complexity is needed
- **H3 ✔** best fixed degree ranges 1–5; none is safe
- **Answer:** which criterion survives depends on whether its preference for simplicity matches the complexity the target region needs
- **Practical:** check the effective sample size before trusting IWCV; report tails, not just medians
- **Limits:** exact weights; Gaussian and tilt shifts; one input per real dataset; polynomials only; unadjusted intervals
- **Next:** estimated weights, flattened weights, weighted fitting, multivariate models
- Questions?

---

# BACKUP SLIDES (for QA; do not present unless asked)

## Backup A — Formulas

- **Target risk:** R_T(d) = E_target[(Y − f̂_d(X))²]
- **Regret ratio:** ρ = R_T(d̂) / min_d R_T(d), per repetition
- **AIC / BIC (additive):** R_emp + 2(k/n)σ² and R_emp + ln(n)(k/n)σ², k = d + 1; *known* σ² or *estimated* σ̂² = R_emp·n/(n − k)
- **AICc:** n ln R_emp + 2k + 2k(k + 1)/(n − k − 1)
- **VC (Lecture Set 4, slide 35):** R_emp · (1 − √(p − p ln p + ln n / (2n)))₊⁻¹, p = h/n, h = d + 1
- **IWCV:** (1/n) Σᵢ wᵢ (yᵢ − f̂ without i's fold (xᵢ))²; CV and IWCV share folds
- **Kish ESS:** (Σw)² / Σw²

## Backup B — VC penalty factor by degree

| n | d = 1 | d = 3 | d = 5 | d = 10 |
|---|---|---|---|---|
| 20 | 2.75 | 4.40 | 7.04 | 42.7 |
| 40 | 1.98 | 2.59 | 3.26 | 5.63 |
| 80 | 1.61 | 1.91 | 2.20 | 2.96 |

Visual: report Figure 6(b).

## Backup C — Effective sample size of the weights (fraction of n)

| shift (δ or λ) | n = 20 | n = 40 | n = 80 |
|---|---|---|---|
| 0 | 1.00 | 1.00 | 1.00 |
| 0.5 | ≈ 0.80 | ≈ 0.79 | ≈ 0.79 |
| 1.0 | 0.49–0.51 | 0.45–0.47 | 0.42–0.43 |

Range over the seven settings: 78–81% at shift 0.5, 42–51% at shift 1. Visual: report Figure 6(a).

## Backup D — Paired outcomes by setting (better / inconclusive / worse for the first criterion)

| Setting | VC–CV no shift (3) | VC–CV shifted (6) | IWCV–CV shifted (6) | VC–IWCV shifted (6) |
|---|---|---|---|---|
| Base | 1/2/0 | 0/6/0 | 0/6/0 | 0/4/2 |
| Cubic | 0/3/0 | 1/5/0 | 0/4/2 | 3/3/0 |
| Noisy | 3/0/0 | 3/3/0 | 1/5/0 | 0/6/0 |
| Quintic | 3/0/0 | 6/0/0 | 0/6/0 | 6/0/0 |
| Abalone | 3/0/0 | 6/0/0 | 0/6/0 | 6/0/0 |
| Airfoil | 2/1/0 | 3/3/0 | 1/5/0 | 1/5/0 |
| Power Plant | 0/1/2 | 0/0/6 | 0/4/2 | 0/0/6 |
| **Total** | **12/7/2** | **19/17/6** | **2/36/4** | **16/18/8** |

Synthetic settings only (24 shifted): VC–CV 10/14/0; IWCV–CV 1/21/2. Intervals are unadjusted and conditions are not independent.

## Backup E — Median regret at the strongest shift (n = 20 / 40 / 80)

| Setting | AICc | BIC_est | VC | CV | IWCV | BESTFIX (degree) |
|---|---|---|---|---|---|---|
| Base | 5.74 / 5.42 / 6.14 | 8.74 / 4.90 / 4.16 | 5.05 / 4.13 / 4.03 | 4.56 / 3.66 / 4.22 | 3.97 / 3.24 / 4.25 | 1.52 / 1.71 / 2.00 (1/1/1) |
| Cubic | 1.00 / 1.00 / 1.00 | 1.03 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.23 / 1.06 / 1.14 | 1.00 / 1.00 / 1.00 (3/3/3) |
| Noisy | 2.86 / 3.07 / 2.98 | 4.83 / 2.93 / 2.36 | 1.99 / 2.25 / 2.13 | 2.09 / 2.52 / 2.49 | 1.88 / 2.42 / 2.36 | 1.29 / 1.39 / 1.55 (1/1/2) |
| Quintic | 2.05 / 2.44 / 1.00 | 3.31 / 2.41 / 1.00 | 1.93 / 2.47 / 1.15 | 2.34 / 3.50 / 1.83 | 2.52 / 4.58 / 2.67 | 2.18 / 1.00 / 1.00 (2/5/5) |
| Abalone | 1.13 / 1.39 / 1.83 | 1.91 / 1.08 / 1.09 | 1.00 / 1.00 / 1.00 | 1.10 / 1.24 / 1.28 | 1.06 / 1.24 / 1.16 | 1.00 / 1.00 / 1.00 (1/1/1) |
| Airfoil | 1.15 / 1.24 / 1.33 | 5.81 / 1.11 / 1.05 | 1.00 / 1.04 / 1.04 | 1.00 / 1.07 / 1.09 | 1.00 / 1.07 / 1.06 | 1.00 / 1.00 / 1.01 (1/1/2) |
| Power Plant | 1.19 / 1.10 / 1.04 | 1.30 / 1.14 / 1.07 | 1.30 / 1.29 / 1.18 | 1.22 / 1.09 / 1.05 | 1.22 / 1.10 / 1.08 | 1.01 / 1.01 / 1.00 (2/3/3) |

This is Table 3 of the report.

## Backup F — Information criteria

- Estimating the noise from the same small sample hurts: Base, δ = 1, n = 20: **AIC_est 29.57, BIC_est 8.74, VC 5.05**
- Across 42 shifted conditions: **BIC_est vs CV 10 / 17 / 15**; **AICc vs CV 6 / 19 / 17**; **VC vs AICc 24 / 12 / 6**
- With the *true* noise variance, additive BIC is VC's closest rival: **VC vs BIC_add 3 / 21 / 0** in the 24 shifted synthetic conditions. That information isn't available in practice.
- Conservatism alone is not enough: BIC_est is conservative but does not beat CV.

## Backup G — Fixed-degree baseline, strong shift (median regret, n = 20 / 40 / 80)

| Setting | Degree 1 | Degree 2 | Degree 3 | Degree 5 |
|---|---|---|---|---|
| Base | 1.52 / 1.71 / 2.00 | 1.90 / 1.81 / 2.19 | 3.88 / 3.06 / 2.73 | 42.95 / 5.47 / 3.41 |
| Cubic | 21.91 / 31.61 / 37.09 | 21.16 / 28.16 / 37.55 | 1.00 / 1.00 / 1.00 | 89.02 / 20.66 / 4.20 |
| Noisy | 1.29 / 1.39 / 1.61 | 1.32 / 1.41 / 1.55 | 2.42 / 1.99 / 1.96 | 118.22 / 8.07 / 3.03 |
| Quintic | 2.23 / 7.61 / 34.58 | 2.18 / 7.41 / 35.74 | 2.70 / 6.96 / 26.24 | 2.55 / 1.00 / 1.00 |
| Power Plant | 1.35 / 1.46 / 1.48 | 1.01 / 1.04 / 1.08 | 1.06 / 1.01 / 1.00 | 2.71 / 1.29 / 1.11 |

Only one shifted condition has any criterion with a lower median than BESTFIX: Quintic, δ = 1, n = 20 (VC 1.93; AICc and BIC_add 2.05; BESTFIX 2.18).

## Backup H — Full results figure

Report Figure 2 (all 7 settings × 3 sample sizes) and Figure 4 (all four degree panels).

## Backup I — Limitations (full list)

- Synthetic functions, noise levels, and Gaussian mean shifts are our choices; every shift moves the target toward larger inputs
- Weights are exact, which is the best case for IWCV; estimated weights would likely add variance
- Real data: one input per dataset, chosen after inspecting diagnostics; shifts constructed inside each pool; label noise compresses regret toward 1; Airfoil frequency has 21 distinct values; Power Plant's five workbook sheets are the same rows, so one was used
- Polynomials only, with h = d + 1
- Not tested: importance-weighted fitting, shift-aware information criteria
- Paired intervals unadjusted; conditions dependent; the 90th-percentile comparison is descriptive (no intervals)
- BESTFIX is optimistic (chosen and evaluated on the same results)

## Backup J — References (status: V = checked against the paper or abstract, R = read before presenting, S = standard citation, check page numbers)

- Akaike (1974), *IEEE Trans. Automatic Control* 19(6):716–723 — S
- Cherkassky & Ma (2003), Comparison of model selection for regression, *Neural Computation* 15(7):1691–1714 — V (abstract)
- Cherkassky & Mulier (2007), *Learning from Data*, 2nd ed., Wiley — course text
- Cherkassky, Shao, Mulier & Vapnik (1999), Model complexity control for regression using VC generalization bounds, *IEEE Trans. Neural Networks* 10(5):1075–1089 — **R** (source of the practical VC bound; added in the final report)
- Hurvich & Tsai (1989), AICc, *Biometrika* 76(2):297–307 — S
- Kish (1965), *Survey Sampling*, Wiley — S
- Kouw, Krijthe & Loog, Robust importance-weighted cross-validation under sample selection bias (arXiv:1710.06514; report cites MLSP 2019) — read; **confirm venue/year**
- Kouw & Loog (2018), Effects of sampling skewness of the importance-weighted risk estimator on model selection, ICPR 2018, pp. 1468–1473 — **R**
- Schwarz (1978), *Annals of Statistics* 6(2):461–464 — S
- Shimodaira (2000), *J. Statistical Planning and Inference* 90(2):227–244 — **R**
- Sugiyama, Krauledat & Müller (2007), IWCV, *JMLR* 8:985–1005 — **R**
- Sugiyama & Müller (2005), Model selection under covariate shift, ICANN 2005, LNCS 3697, pp. 235–240 — V (abstract)
- Vapnik (1998), *Statistical Learning Theory*, Wiley — S
- Data: UCI Abalone (Nash et al., 1994); UCI Airfoil Self-Noise (Brooks, Pope & Marcolini, 1989); UCI Combined Cycle Power Plant (Tüfekci & Kaya, 2014) and Tüfekci (2014), *Int. J. Electrical Power & Energy Systems* 60:126–140
- Course: Cherkassky, Lecture Set 4 (slide 35: practical VC bound; slides 52–53: AIC/BIC forms)
- **No longer cited:** Chen & Yang (2019, AWSRM), the domain-generalization and OOD surveys. Mention them only if asked (see QA 15).

**Terminology (same words on every slide):** *regret ratio*, *hit rate*, *BESTFIX (hindsight reference)*, *covariate shift*, *inconclusive* (not "tie" on slides).

The QA preparation is in `Final_Presenter_Notes.md`.
