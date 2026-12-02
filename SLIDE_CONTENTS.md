# Slide Contents — Model Selection Under Covariate Shift

**Course:** Predictive Learning from Data — midterm research project (group of three)
**Format:** 12 minutes presentation + 3 minutes QA. Slides to Moodle before **10/26 23:59**. Presentation **10/27**.
**Numbers** on these slides come from `RESULTS_AND_FINDINGS.md` (copied from the result CSVs). If a number changes there, change it here.

## How the slides map to the guideline

| Guideline section | Slides | Time |
|---|---|---|
| 1. Title / topic | 1 | 0:20 |
| 2. Research problem / justification | 2–3 | 1:50 |
| 3. Gap in the literature | 4–5 | 2:05 |
| 4. Aim, question, hypotheses | 6 | 0:50 |
| 5. Method and methodology (incl. resources, ethics) | 7–9 | 2:50 |
| Preliminary (pilot) results *(extra; see note)* | 10–11 | 2:45 |
| 6. Summary / proposed outcomes | 12 | 0:50 |
| **Total** | **12 slides** | **≈ 11:30** (30 s buffer) |

> **If the instructor says results are not required**, compress slides 10–11 into one slide (use the cross-setting table) and give the saved time to slides 4–5 and 7–9.

## Before you build: checklist

- [ ] Read in full before presenting: AWSRM (Chen & Yang 2019), Kouw & Loog (2018, ICPR), Sugiyama et al. (2007). Already checked: Cherkassky & Ma (2003) abstract, Sugiyama & Müller (2005) abstract, Kouw, Krijthe & Loog (arXiv 1710.06514, read). Items marked **[verify]** are still unconfirmed.
- [ ] Figures to export (from your local result folders): `<out>/base/fig_regret_vs_shift.png`, `<out>/quintic/fig_regret_vs_shift.png`, `<out>/abalone_shell/fig_regret_vs_shift.png`, and one `fig_ess.png`.
- [ ] Use the same color for each criterion on every slide.
- [ ] Keep each slide to ≤ 6 short bullets or one figure plus 2–3 bullets.
- [ ] Rehearse with a timer; cut text, not time.

---

# MAIN SLIDES

## Slide 1 — Title *(0:20)*

**On the slide**
- **Which Model-Selection Criterion Survives Covariate Shift?**
- VC Penalization, AIC/BIC, and Cross-Validation on Small Samples
- Names, course, date (10/27)

**Say**
"Our project asks a simple question: when the data you deploy on differ from the data you trained on, can you still trust the way you picked your model?"

---

## Slide 2 — The problem *(1:00)*

**On the slide**
- Models are trained on one input distribution and used on another (heavier, older, or rarer cases).
- Choosing model **complexity** is already hard with few training examples.
- Standard criteria (AIC, BIC, cross-validation, VC bounds) were built assuming train and test look alike.
- **Question:** which criterion still picks a good model when the inputs shift?

**Visual:** simple sketch of two overlapping input histograms (training vs. shifted test).

**Say**
"Covariate shift means the distribution of the inputs changes, but the relationship between input and output stays the same. We only have small samples, so picking the right complexity matters a lot. The usual criteria assume that training and test data come from the same distribution. We want to know which ones still work when that fails."

---

## Slide 3 — The criteria we compare *(0:50)*

**On the slide** (table)

| Criterion | What it uses | Sees the shift? | Concern (a hypothesis we test) |
|---|---|---|---|
| AIC / BIC | training error + parameter-count penalty | No | derived for i.i.d. data; AIC overfits at small n |
| CV | held-out error on the source distribution | No | estimates source risk, not target risk |
| IWCV | held-out error reweighted by the density ratio | Yes (needs weights) | weights concentrate → high variance at small n |
| VC penalty | training error × complexity factor from the VC bound | No | conservative; its guarantee is for the source distribution |

**Say**
"These are the four families. Only importance-weighted CV knows about the shift, and it needs the weights. The others do not see the shift at all. The concerns in the last column are hypotheses, not results."

---

## Slide 4 — What is known *(1:15)*

**On the slide**
- **Classical comparison (i.i.d. data):** Cherkassky & Ma (2003) — VC/SRM consistently better than AIC and similar to BIC (linear, subset-selection, and kNN regression)
- **Shift-aware model selection:** Sugiyama & Müller (2005) — alternative generalization-error estimator; Sugiyama et al. (2007) — importance-weighted CV, unbiased given the weights
- **Weights are fragile when samples are small:** Kouw & Loog (2018); Kouw, Krijthe & Loog — estimator variance grows with weight variance; control variate as a fix
- **A different question:** Chen & Yang (2019, AWSRM) adapts *training* under shift; domain-generalization and OOD-evaluation surveys (Zhou et al.; Yu et al.) cover robust learning and evaluation

**Say**
"There are three strands. First, classical comparisons of VC-based selection with AIC and BIC, but on i.i.d. data. Second, covariate-shift work that mostly repairs the validation estimate with importance weights. Third, evidence that those weights become unreliable when samples are small. Other lines, such as AWSRM and domain generalization, study how to train robust models, which is a different question from how to choose between selection criteria."

**Notes:** Sugiyama et al. (2007), Kouw & Loog (2018), and AWSRM **[read before presenting]**.

---

## Slide 5 — The gap and our contribution *(0:50)*

**On the slide**
- **Gap:** we found **no controlled comparison** placing VC penalization alongside AIC/BIC and CV/IWCV across **sample size** and **shift strength**
- Shift-aware information-criterion variants exist; we do **not** test them (next step)
- **Contribution:** a reproducible simulation benchmark plus a real-data check, with a **simple fixed-degree baseline** to test whether selecting adds value
- *Literature search is ongoing; absence of results is not proof of absence.*

**Say**
"We do not claim the field is empty. We claim that, in our search, these criteria have not been compared side by side under controlled shift and small samples. Our contribution is a controlled benchmark that tells a practitioner when each criterion is worth using."

---

## Slide 6 — Aim, question, hypotheses *(0:50)*

**On the slide**
- **Aim:** compare how well model-selection criteria choose polynomial complexity under covariate shift with small samples.
- **Research question:** How do training-set size and shift strength affect the ability of each criterion to select a model with low error on the shifted target distribution?
- **Exploratory hypotheses**
  - H1: importance-weighted CV has limited advantage over CV at small n.
  - H2: conservative penalties (VC, BIC) lose less than CV under shift when the model family is misspecified.
  - H3: no single fixed model complexity wins in all settings.
- *Results are reported whichever way they go.*

**Say**
"The hypotheses are exploratory. They came out of our pilot phase, so treat them as framing rather than formal tests."

---

## Slide 7 — Method 1: experimental design *(1:00)*

**On the slide**
- Training inputs x ~ N(0,1); test inputs x ~ N(δ,1); **δ ∈ {0, 0.5, 1.0}** (0 = no-shift control)
- Candidates: polynomial regression, degrees 1–10
- **n ∈ {20, 40, 80}**; **300 repetitions** per condition; fixed seed
- Importance weights **exact** by construction: w(x) = N(x;δ,1) / N(x;0,1)

| Scenario | Target f(x) | Noise sd | Why |
|---|---|---|---|
| base | sin(1.5x) + 0.3x | 0.3 | family misspecified |
| cubic | 0.3x³ − 0.5x | 0.3 | well specified |
| noisy | same as base | 0.6 | more noise |
| quintic | 0.05x⁵ − 0.3x³ + 0.5x | 0.3 | needs degree 5 |

**Say**
"We keep the experiment fully controlled: Gaussian inputs, a known target, and exact importance weights. Four scenarios let us see when the answer changes."

---

## Slide 8 — Method 2: criteria and metrics *(1:00)*

**On the slide**
- **Criteria:** AIC and BIC (lecture's additive forms: known noise, and noise estimated from the sample), VC penalization (slide-35 bound, h = degree + 1), 5-fold CV, 5-fold importance-weighted CV
- **Primary metric — regret ratio:** test MSE of the selected model ÷ test MSE of the best candidate on that repetition (1 = optimal)
- **Reported as medians** (errors are heavy-tailed); **paired bootstrap 95% intervals**
- **Effective sample size** of the weights (Kish) to measure weight concentration
- **Reference baseline:** best *fixed* degree in hindsight ("BESTFIX")

**Say**
"We report medians because high-degree polynomials sometimes explode on shifted points, so means are dominated by a few huge errors. The fixed-degree baseline asks whether selecting from data beats simply fixing a sensible complexity; it uses hindsight, so it is a reference, not a competitor."

---

## Slide 9 — Method 3: real data, resources, ethics *(0:50)*

**On the slide**
- **Real data:** UCI Abalone, N = 4,177; input = shell weight, target = rings
- **Shift:** the data pool is reweighted toward larger shell weights (tilt λ ∈ {0, 0.5, 1.0}); labels stay real; weights exact relative to the pool
- **Resources:** laptop, Python (numpy, pandas, matplotlib); public dataset; a few minutes of compute per setting; team of three
- **Ethics / safety:** public, non-personal measurement data; no human participants; no animals handled by us → no ethics approval needed
- **Reproducibility:** scripts, fixed seed, all outputs saved as CSV

**Say**
"For real data we use abalone measurements. We treat the dataset as a finite population and tilt it toward larger shell weights, so the labels are real and only the input distribution changes. Everything runs on a laptop and uses public data."

---

## Slide 10 — Pilot results 1: synthetic *(1:30)*

**On the slide** — median regret ratio at strong shift (δ = 1.0), n = 20 / 40 / 80

| Criterion | base | quintic |
|---|---|---|
| BIC (known noise) | 5.22 / 4.26 / 4.21 | 2.05 / 2.13 / 1.00 |
| AIC (noise estimated) | 29.57 / 11.04 / 7.15 | 5.01 / 4.59 / 1.00 |
| **VC** | 5.05 / 4.13 / 4.03 | 1.93 / 2.47 / 1.15 |
| CV | 4.56 / 3.66 / 4.22 | 2.34 / 3.50 / 1.83 |
| IWCV | 3.97 / 3.24 / 4.25 | 2.52 / 4.58 / 2.67 |
| Best fixed degree (hindsight) | 1.52 / 1.71 / 2.00 | 2.18 / 1.00 / 1.00 |

- **IWCV did not reliably beat CV:** across the 24 shifted synthetic cells (4 scenarios), 1 better / 21 ties / 2 worse
- **VC vs. CV:** 10 better / 14 ties / 0 worse
- Estimating the noise from a small sample hurts AIC/BIC (n = 20)
- *Base and quintic shown as the two ends of the range. Cubic (most criteria tie) and noisy (same pattern as base): see backup.*

**Visual:** `fig_regret_vs_shift.png` for base and quintic (or the table above).

**Say**
"Lower is better, and one is optimal. In the base scenario every criterion loses a lot under strong shift, but a simple fixed model does better than all of them. In the quintic scenario, where the truth is more complex, the picture flips: at n = 80, the fixed low-degree models have regret above 20, while the criteria find the right degree. Importance-weighted CV did not help in our setting, even with exact weights. The cubic and noisy scenarios are in the backup: in cubic almost everything ties because the true model is in the family, and noisy looks like base."

---

## Slide 11 — Pilot results 2: real data and the baseline *(1:15)*

**On the slide** — Abalone, median regret at λ = 1.0, n = 20 / 40 / 80

| Criterion | Regret |
|---|---|
| **VC** | 1.00 / 1.00 / 1.00 |
| CV | 1.10 / 1.24 / 1.28 |
| IWCV | 1.06 / 1.24 / 1.16 |
| BIC (likelihood form) | 1.45 / 1.04 / 1.07 |
| AIC (noise estimated) | 4.48 / 2.12 / 2.43 |
| Best fixed degree (hindsight) | 1.00 / 1.00 / 1.00 |

- VC matched the hindsight-best fixed model and beat CV, IWCV, and BIC in **all 9 cells**; in the 6 shifted cells: VC vs. CV 6 / 0 / 0, VC vs. IWCV 6 / 0 / 0, IWCV vs. CV 0 / 6 / 0 (better / tie / worse)
- **But** the best fixed degree is **1** (near-linear relation) — conservative criteria are favored here
- **No fixed degree is safe:** degree 2 has regret 21–38 in the cubic scenario and 36 in quintic at n = 80

**Visual:** abalone `fig_regret_vs_shift.png`.

**Say**
"On real data, VC essentially matched the best fixed model. We should be careful: the abalone relation is nearly linear, so a conservative criterion has an easy job. The synthetic scenarios show the other side: when more complexity is needed, a low fixed degree fails badly, and the criteria act as insurance."

---

## Slide 12 — Summary and proposed outcomes *(0:50)*

**On the slide**
- **What we found (pilot, 30 shifted cells over 5 settings):** IWCV with exact weights did not reliably beat CV (1 / 27 / 2); VC was never significantly worse than CV and often better (16 / 14 / 0), without noise information; no fixed complexity is safe across settings
- **Limits:** one synthetic family, one real dataset, polynomial models, exact weights, no multiplicity correction
- **Next steps:** estimated weights; shift-aware information criteria; other shift types; other model families (kNN, SVM); more real datasets; practical guidance on when each criterion pays off
- **Proposed outcome:** an evidence-based guide for choosing a selection criterion under covariate shift with small samples
- Questions?

**Say**
"In short: conservatism helps under shift when the truth is simple or the sample is small, importance weighting did not pay off here, and no single fixed model is safe. These are pilot results from a controlled design, so the next steps are about testing how far they generalize."

---

# BACKUP SLIDES (for QA; do not present unless asked)

## Backup A — Formulas

- **AIC (additive, known σ²):** R_emp + 2(d/n)σ²
- **BIC (additive, known σ²):** R_emp + ln(n)·(d/n)·σ²
- **Estimated noise:** σ̂² = R_emp · n / (n − d), plugged into the same forms
- **VC penalization (Lecture Set 4, slide 35):** R_emp · (1 − √(h/n − (h/n) ln(h/n) + ln n / (2n)))₊⁻¹, with h = degree + 1
- **Regret ratio:** MSE(selected) / MSE(best candidate), per repetition
- **Kish effective sample size:** (Σw)² / Σw² ÷ n

## Backup B — Effective sample size of the weights

| shift δ or tilt λ | n = 20 | n = 40 | n = 80 |
|---|---|---|---|
| 0.0 | 1.00 | 1.00 | 1.00 |
| 0.5 | 0.80 | 0.79 | 0.79 |
| 1.0 | 0.49 | 0.45 | 0.42 |

(Synthetic. Abalone is 0.49 / 0.46 / 0.43 at λ = 1.0.)

## Backup C — Win / tie / loss by setting (shifted cells; A better / tie / A worse)

| Comparison | base | cubic | noisy | quintic | **Synthetic (24 cells)** | abalone (6 cells) | **All (30 cells)** |
|---|---|---|---|---|---|---|---|
| IWCV vs CV | 0/6/0 | 0/4/2 | 1/5/0 | 0/6/0 | **1/21/2** | 0/6/0 | **1/27/2** |
| VC vs CV | 0/6/0 | 1/5/0 | 3/3/0 | 6/0/0 | **10/14/0** | 6/0/0 | **16/14/0** |
| VC vs IWCV | 0/4/2 | 3/3/0 | 0/6/0 | 6/0/0 | **9/13/2** | 6/0/0 | **15/13/2** |

"Better/worse" means the 95% paired bootstrap interval excludes 1. Cells are not independent; no multiplicity correction.

## Backup D — Fixed-degree baseline, strong shift (δ = 1.0), n = 20 / 40 / 80

| Scenario | Degree 1 | Degree 2 | Degree 3 | Degree 5 |
|---|---|---|---|---|
| base | 1.52 / 1.71 / 2.00 | 1.90 / 1.81 / 2.19 | 3.88 / 3.06 / 2.73 | 42.95 / 5.47 / 3.41 |
| cubic | 21.91 / 31.61 / 37.09 | 21.16 / 28.16 / 37.55 | 1.00 / 1.00 / 1.00 | 89.02 / 20.66 / 4.20 |
| noisy | 1.29 / 1.39 / 1.61 | 1.32 / 1.41 / 1.55 | 2.42 / 1.99 / 1.96 | 118.22 / 8.07 / 3.03 |
| quintic | 2.23 / 7.61 / 34.58 | 2.18 / 7.41 / 35.74 | 2.70 / 6.96 / 26.24 | 2.55 / 1.00 / 1.00 |

(All values are median regret ratios; full tables for degrees 1–6 are in `RESULTS_AND_FINDINGS.md`, Section 3.4.)

## Backup E — Limitations

- Target functions, noise levels, Gaussian shifts, and exact weights are our design choices
- Best-fixed-degree baseline is optimistic (hindsight)
- Known-noise AIC/BIC have information the others lack
- Real data: one dataset, one input, near-linear relation, finite-pool weights, noise floor included in the ratio
- Medians and intervals without multiplicity correction; 30 comparison cells are not independent
- No mechanism tested for why VC wins

## Backup F — The two scenarios not shown on slide 10 (median regret at δ = 1.0, n = 20 / 40 / 80)

| Criterion | cubic (true degree 3) | noisy (base target, noise sd 0.6) |
|---|---|---|
| BIC (known noise) | 1.00 / 1.00 / 1.00 | 2.29 / 2.48 / 2.26 |
| AIC (noise estimated) | 2.13 / 1.01 / 1.01 | 10.85 / 4.57 / 4.22 |
| **VC** | 1.00 / 1.00 / 1.00 | 1.99 / 2.25 / 2.13 |
| CV | 1.00 / 1.00 / 1.00 | 2.09 / 2.52 / 2.49 |
| IWCV | 1.23 / 1.06 / 1.14 | 1.88 / 2.42 / 2.36 |
| Best fixed degree (hindsight) | 1.00 / 1.00 / 1.00 | 1.29 / 1.39 / 1.55 |

- **Cubic:** the true model is in the family, so nearly every criterion finds degree 3 and ties; the notable result is IWCV being *worse* than CV (n = 20 and 80).
- **Noisy:** same pattern as base; the low fixed degrees still beat every criterion under strong shift.

## Backup G — References (status: V = checked, L = seen in a reference list, R = read before presenting)

- Cherkassky, V. & Ma, Y. (2003). Comparison of model selection for regression. *Neural Computation* 15, 1691–1714. doi:10.1162/089976603321891864 — V (abstract)
- Sugiyama, M. & Müller, K.-R. (2005). Model selection under covariate shift. ICANN 2005, LNCS 3697, pp. 235–240. doi:10.1007/11550907_37 — V (abstract)
- Sugiyama, M., Krauledat, M. & Müller, K.-R. (2007). Covariate shift adaptation by importance weighted cross validation. *JMLR* 8, 985–1005. — L; **R**
- Kouw, W. M., Krijthe, J. H. & Loog, M. Robust importance-weighted cross-validation under sample selection bias. arXiv:1710.06514 (confirm venue/year) — read
- Kouw, W. M. & Loog, M. (2018). Effects of sampling skewness of the importance-weighted risk estimator on model selection. ICPR 2018, pp. 1468–1473. — L; **R**
- Kouw, W. M. & Loog, M. On regularization parameter estimation under covariate shift. arXiv:1608.00250 — L; **R**
- Chen & Yang (2019). Tailoring density ratio weight for covariate shift adaptation. *Neurocomputing* 333:135–144 (AWSRM) — L (abstract level); **R**
- Shimodaira, H. (2000). Improving predictive inference under covariate shift by weighting the log-likelihood function. *J. Statistical Planning and Inference* 90(2):227–244. — L; **R**
- Hastie, T., Tibshirani, R. & Friedman, J. (2001). *The Elements of Statistical Learning*. — via Cherkassky & Ma
- Course: Cherkassky, Lecture Set 4 (slide 35: practical VC bound; slides 52–53: AIC/BIC forms) — read
- Data: UCI Machine Learning Repository, Abalone (N = 4,177).
- Context only (not independently checked): Zhou et al., Domain generalization: a survey (TPAMI 2022); Yu et al., A survey on evaluation of OOD generalization (2024)

---

# QA PREP (3 minutes: keep answers to ~30 seconds)

1. **How is this different from Cherkassky & Ma (2003)?**
   They compare SRM/VC with AIC/BIC for i.i.d. data. We add covariate shift, CV and importance-weighted CV, small samples, and a fixed-degree baseline.

2. **Why polynomials only?**
   Complexity is known (h = degree + 1), so the VC penalty is clean. For kNN the VC dimension needs approximations. It is a limitation, and a natural next step.

3. **Is the VC bound valid under covariate shift?**
   Its guarantee is for the source distribution, so it does not "see" the shift. We treat its behavior under shift as an empirical question.

4. **Isn't IWCV with exact weights unfair to the others?**
   It is the best case for IWCV, so failing to win there is informative. With estimated weights it would probably do worse, but we did not test that.

5. **Isn't the best-fixed-degree baseline unfair?**
   Yes, it uses hindsight. It is a reference, not a competitor. The fixed-degree tables show that no single degree is safe across settings.

6. **Why medians, not means?**
   High-degree polynomials explode on some shifted points, so means are dominated by a few huge errors.

7. **Did you correct for multiple comparisons?**
   No. We read patterns across cells, not single intervals, and we say so as a limitation.

8. **Why does VC win on abalone?**
   The relation is nearly linear, so a conservative criterion has an easy job. We did not test a mechanism.

9. **Is the real-data shift realistic?**
   It is constructed: we tilt a finite pool toward larger inputs. Labels are real; weights are exact relative to the pool, not to any real-world population.

10. **Known-noise AIC/BIC have an advantage. Why include them?**
    They match the lecture and Cherkassky & Ma. We also include estimated-noise versions; VC needs neither.

11. **What is AWSRM?**
    A 2019 method for *training* under covariate shift with adaptive weights. It does not compare model-selection criteria. *(Read it before the talk.)*

12. **What would you do with more time?**
    Estimated weights, other shift types, kNN and SVM, more and multivariate real datasets, and analysis of means as well as medians.

13. **Why only one real dataset?**
    Time. We also examined UCI Concrete and rejected it: discrete clumped ages and a noisy relationship make the tilt unrepresentative.

14. **Does the project need ethics approval?**
    No. The data are public, non-personal measurements; no human participants.

15. **Why not use shift-aware AIC or other information-criterion variants?**
    They exist (e.g., Sugiyama & Müller 2005; Shimodaira 2000 for likelihood weighting) and we did not test them. Ordinary AIC/BIC ignore the weights. It is a limitation and a natural next step.

16. **Modern research studies robust learning (domain generalization, DRO, IRM). Why is your work still valuable?**
    Those works study how to *learn* robust models. We study how to *choose* among models and complexities under shift. Even with a robust learner, someone must still choose complexity and hyperparameters, so the two problems are complementary.

17. **Why polynomial regression and not modern methods?**
    The simplicity is deliberate: complexity is explicit, the data-generating process is known, shift is controlled, and thousands of repetitions are cheap. That isolates the effect of the selection criterion.

18. **Is model selection under shift really underexplored?**
    We claim a specific gap, not a blank field: in our search we found no controlled comparison of these classical criteria under small-sample covariate shift. Related work exists, for example OOD performance prediction and importance-weighted validation.

19. **One-sentence defense if the relevance is challenged:**
    "Modern research builds robust learners under distribution shift; we study the equally important question of how to choose models under shift, because even robust learners need a reliable way to choose complexity and hyperparameters."

**Terminology (use the same words on every slide):** *regret ratio* (the literature review says "Error Ratio") and *hit rate* (the review says "Selection Frequency").

20. **Why do the slides show only base and quintic?**
    They are the two ends of the range: a misspecified family where a simple model wins, and a complex truth where selection matters. All four scenarios are in the totals, and cubic and noisy are in Backup F.
