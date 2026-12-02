# Presenter notes — final project

This script supports the final 12-slide outline. Aim for about 11 minutes 30 seconds, leaving roughly 30 seconds of buffer within the 12-minute slot.

**Check before presenting:** Keep the counts scoped to their comparison set. The 24 shifted synthetic cells give VC-vs-CV = **10/14/0**; all 42 shifted cells across the synthetic and three real-data cases give **19/17/6** (better / tie / worse). The six losses are all in the Power Plant case. The paired intervals are unadjusted and exploratory.

**Literature check:** Verify the items marked **R** in `RESULTS_AND_FINDINGS.md` before relying on detailed claims about those papers; the venue/year for Kouw, Krijthe & Loog is still unconfirmed in the project notes.

# Slide 1 — Title (≈20 sec)

Good morning everyone.

Our project is called **"Which Model-Selection Criterion Survives Covariate Shift?"**

In machine learning, we often spend a lot of effort selecting a model before deployment. However, the data distribution we encounter after deployment may not be the same as the one used during training.

This leads to our main question:

**When the training and testing distributions differ, can we still trust the criterion that selected our model?**

Today, we will compare several common model-selection criteria and investigate how they behave under covariate shift, especially when only a small amount of training data is available.

---

# Slide 2 — The Problem (≈1 min)

First, let us understand the problem.

Imagine a model is trained using data collected from one population, but after deployment it is applied to a different population.

For example, a healthcare model may be trained using mostly younger patients, but later be used on an older population.

In this situation, the distribution of the inputs changes, while the relationship between inputs and outputs remains the same.

This phenomenon is known as **covariate shift**.

The challenge is that many popular model-selection methods assume that training and testing data come from the same distribution.

When that assumption no longer holds, the model selected during training may not perform well on the target data.

Therefore, we ask:

**Which model-selection criterion remains reliable when covariate shift occurs?**

---

# Slide 3 — The Criteria We Compare (≈50 sec)

To answer this question, we compare five commonly used model-selection criteria.

The first two are **AIC** and **BIC**.

These methods balance training error and model complexity using penalty terms.

Next, we consider **Cross-Validation**, or CV, which estimates performance using held-out validation data.

We also include **Importance-Weighted Cross-Validation**, or IWCV.

Unlike ordinary CV, IWCV explicitly accounts for covariate shift through importance weights.

Finally, we evaluate **VC penalization**, which is derived from statistical learning theory and controls model complexity using a VC-based bound.

An important observation is that among these methods, **IWCV is the only one specifically designed to address covariate shift**.

The others do not directly incorporate information about the distribution shift.

---
# Slide 4 — What Is Already Known (≈1 min 15 sec)

We reviewed several studies related to model selection under covariate shift.

First, Cherkassky and Ma compared AIC, BIC, and SRM under the standard i.i.d. setting, and found that SRM was comparable to BIC and generally better than AIC in the settings they studied.

Next, Sugiyama and Müller introduced importance-weighted risk estimation for model selection under covariate shift.

Later, Sugiyama and colleagues proposed IWCV, which provides an unbiased estimate of target risk when the importance weights are correct.

However, Kouw and Loog point out an important limitation: large or variable importance weights can lead to high variance and unstable model-selection results, especially with small samples.

Finally, Chen and Yang proposed AWSRM, which adapts structural risk minimization to covariate shift. However, their work focuses on model training rather than comparing model-selection criteria.

Overall, the work we reviewed focuses on shift-aware estimation or learning under covariate shift. This is a summary of our literature search, not a claim that no related work exists.

---
# Slide 5 — The Gap and Our Contribution (≈50 sec)

Based on our literature review, most existing studies focus on either shift-aware estimation or learning under covariate shift.

In our search, we found no controlled comparison of AIC, BIC, VC or SRM, CV, and IWCV across different sample sizes and shift strengths.

This is the research gap we aim to address.

Our contribution is not a new algorithm.

Instead, we build a controlled simulation benchmark and include three real-data univariate case studies: Abalone, Airfoil Self-Noise, and Combined Cycle Power Plant.

We also include a simple fixed-degree baseline to evaluate whether model selection actually provides additional value. Shift-aware information-criterion variants exist, but we did not test them.

Together, this allows us to systematically study when each criterion works well and when it may fail.

---

# Slide 6 — Aim, Research Question, and Hypotheses (≈50 sec)

Based on this gap, we define our research objective.

Our aim is to compare how well different model-selection criteria choose polynomial model complexity under covariate shift.

This leads to our research question:

**How do training-set size and shift strength affect the ability of each criterion to select models with low target-distribution error?**

We also formulate three exploratory hypotheses.

First, we expect that IWCV may have only limited advantages over ordinary CV when the sample size is small.

Second, we expect that more conservative approaches, such as VC penalization or BIC, may be more robust under distribution shift.

Third, we do not expect any single fixed model complexity to perform well across all scenarios.

These hypotheses serve as motivation for the experiments, and we report the results regardless of whether the hypotheses are supported.

With that, I will now move on to our experimental design.

# Slide 7 — Experimental Design (≈1 min)
To keep the study controlled, training inputs are drawn from a standard Gaussian distribution, while test inputs are drawn from a Gaussian distribution shifted by δ.

We use δ values of 0, 0.5, and 1.0, where 0 is the no-shift control and 1.0 is the strongest shift.

For model selection, we use polynomial regression with candidate degrees from 1 to 10. We evaluate sample sizes of 20, 40, and 80, with 300 repetitions per condition.

The four target scenarios are a misspecified sine-based function, a well-specified cubic, a noisier version of the sine-based function, and a quintic that requires greater model complexity.

Because both input distributions are known, we can compute the importance weights exactly. This lets us isolate the effect of shift strength, sample size, noise, and model complexity.

# Slide 8 — Criteria and Metrics (≈1 min)

In this study, we compare five model-selection criteria: AIC, BIC, VC penalization, CV, and IWCV.

Our primary evaluation metric is the regret ratio, which is the test MSE of the selected model divided by the test MSE of the best candidate model.

A regret ratio of one is optimal, so values closer to one indicate better model selection.

We report median regret ratios instead of means because a few high-degree polynomials can produce extremely large errors under covariate shift.

We also report paired bootstrap 95% confidence intervals and track the effective sample size of the importance weights.

Finally, we include BESTFIX, the best single fixed degree chosen in hindsight. It is an optimistic reference rather than a deployable competitor, and it helps us see whether any one degree is safe across the different settings.

# Slide 9 — Real Data, Resources, and Ethics (≈50 sec)
Besides the synthetic study, we use three public datasets as finite pools: Abalone, Airfoil Self-Noise, and Combined Cycle Power Plant.

For consistency with our univariate polynomial design, each real-data run uses one selected input: shell weight for Abalone, frequency for Airfoil, and ambient temperature for Power Plant.

We create covariate shift by tilting each pool toward larger values of its selected input while keeping the recorded labels unchanged. The weights are exact relative to each finite pool, not to a real-world target population. These are univariate case studies, not multivariate evaluations.

The experiments use Python on a standard laptop and public datasets. The Power Plant workbook contains five shuffled copies of the same observations; we use one copy only.

The datasets contain non-personal measurements and we did not handle any animals, so ethics approval was not required for this project.

For reproducibility, we use fixed seeds and save the outputs as CSV files.

# Slide 10 — Synthetic Results (≈1 min 30 sec)
At strong shift in the base scenario, every selection method has substantial regret, and the hindsight-best fixed degree does better than the criteria.

In the quintic scenario, where greater complexity is needed, low fixed degrees fail badly as the sample grows; at n = 80, degrees 1 to 3 have regret above 20. The hindsight-best fixed degree is not a fair practical competitor, because its choice uses the test results.

Across the 24 shifted synthetic cells, IWCV with exact weights beat CV once, tied 21 times, and was worse twice. VC beat CV in 10 cells, tied in 14, and was never worse. These are paired-bootstrap comparisons without a multiple-comparison correction, so we describe the pattern rather than claim a universal winner.

# Slide 11 — Real-Data Results (≈1 min 15 sec)
The real-data results differ by dataset. At the strongest tilt, VC's median regret is about 1.00 to 1.04 on Airfoil, close to CV and IWCV. On Abalone, VC matches the hindsight-best degree-1 model.

Power Plant gives a different result: CV's median regret is 1.22, 1.09, and 1.05 at n = 20, 40, and 80; VC's is 1.30, 1.30, and 1.18. VC is worse than CV in all six shifted Power Plant cells under the paired comparisons. These intervals are unadjusted.

At strong shift, CV and IWCV select median degrees 2, 3, and 3 on Power Plant, matching the hindsight-best fixed-degree pattern; VC selects 1, 1, and 2. This is descriptive evidence for this selected input, not a general explanation of VC behavior.

# Slide 12 — Conclusions and Limitations (≈50 sec)
Across 42 shifted comparison cells, IWCV beat CV twice, tied 36 times, and was worse four times. VC beat CV in 19 cells, tied in 17, and was worse in six; all six losses are from the Power Plant case.

The results do not identify one universally best criterion. They suggest performance depends on the relationship, the selected input, sample size, and shift strength. The fixed-degree baseline also shows why a degree that works in one setting may fail in another.

Our real-data runs are univariate, use constructed finite-pool shifts and exact pool-relative weights, and do not test all predictors. The paired comparisons are exploratory, with no multiplicity correction.

Future work could estimate the importance weights, extend the design to multivariate models, and test additional shift types. We do not treat additional datasets alone as evidence unless they test a specific question.

Thank you, and we welcome any questions.