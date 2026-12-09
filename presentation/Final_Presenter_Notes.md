# Presenter notes — final project

This script goes with the 12-slide plan in `SLIDE_CONTENTS.md`. It runs about **11 minutes**, which leaves roughly a minute of buffer in the 12-minute slot. At a normal pace (about 140 words a minute) each slide's script fits its time; if you run long, cut the sentences marked *(optional)*.

**Updated 2026-12-08** to match the final report. The story changed since the midterm. Say "VC wins, but not because of shift", never "VC is robust to shift".

**Suggested split (change as you like):**

| Speaker | Slides | Time |
|---|---|---|
| Speaker 1 | 1–5 (problem, criteria, literature, hypotheses) | ≈ 3:55 |
| Speaker 2 | 6–8 (design, real data, metrics) | ≈ 2:40 |
| Speaker 3 | 9–12 (results, conclusions) | ≈ 4:30 |

**Numbers to get exactly right:**

- IWCV vs CV, 42 shifted conditions: **2 better, 36 inconclusive, 4 worse**
- IWCV's 90th-percentile regret is higher in **32 of 42**
- VC vs CV: shifted **19 / 17 / 6**; no shift **12 / 7 / 2**
- Effective sample size at strong shift: **42–51%** of n
- All of VC's six shifted losses to CV are in **Power Plant**

**Literature check:** read Sugiyama et al. (2007), Kouw & Loog (2018), and Shimodaira (2000) before the talk. Don't describe any paper in more detail than you have read.

---

# Slide 1 — Title (≈ 20 s)

Good morning, everyone. Our project is called **"Which Model-Selection Criterion Survives Covariate Shift?"**

The question is simple: when the data a model meets after deployment differ from the data it was trained on, can we still trust the method we used to choose that model?

---

# Slide 2 — The problem (≈ 1 min)

Models are usually trained on one population and then used on another. A model that predicts a power plant's output from temperature might be fitted on a year of mixed weather and then used through a hot summer.

When the distribution of the inputs changes but the relationship between input and output stays the same, this is called **covariate shift**.

Covariate shift doesn't change the best possible model. What it changes is **which mistakes matter**. Regions that were rare in training become common at deployment, and a flexible model can behave very badly there. You can see it on the slide: the high-degree curves fly off exactly where the shifted data now sits.

Choosing model complexity from a small sample is already hard. So our question is: **which selection criterion still picks a good model when the inputs shift?**

---

# Slide 3 — The criteria we compare (≈ 45 s)

We compare four families of criteria.

**AIC and BIC**, and the small-sample correction AICc, add a penalty for the number of parameters to the training error.

**VC penalization** comes from statistical learning theory. It multiplies the training error by a factor that grows with model complexity relative to the sample size.

**Cross-validation** estimates error on held-out training data.

**Importance-weighted cross-validation**, or IWCV, reweights each held-out error by how much more likely that point is under the target distribution.

Only IWCV is designed for shift. It is unbiased when the weights are correct, and we gave it the *exact* weights, so it gets its best possible chance.

---

# Slide 4 — What is known, and the gap (≈ 1 min)

There are three strands of related work.

First, on ordinary data with no shift, Cherkassky and Ma found that VC-based selection did better than AIC and about as well as BIC.

Second, for covariate shift, Shimodaira showed that weighting by the density ratio corrects estimation, and Sugiyama and colleagues built on this to propose importance-weighted cross-validation.

Third, Kouw and Loog showed that importance weights increase the variance of these estimates, which matters most when samples are small.

What we did not find is a controlled comparison that puts VC, AIC and BIC, CV, and IWCV side by side across **sample size** and **shift strength**. We are not claiming the field is empty, only that our search found no such study.

That is our contribution: a controlled benchmark with a no-shift control in every setting, plus three real-data case studies.

---

# Slide 5 — Aim, question, hypotheses (≈ 50 s)

Our aim is to compare how well these criteria choose polynomial complexity under covariate shift with small samples.

The research question: **how do training size and shift strength affect each criterion's ability to choose a model with low error on the target distribution?**

We had three exploratory hypotheses, formulated during the project and not pre-registered.

**H1:** IWCV has limited advantage over CV when samples are small.

**H2:** conservative penalties like VC and BIC lose less than CV under shift when the model family is misspecified.

**H3:** no single fixed degree works in every setting.

We'll come back to each one at the end and tell you which held up and which did not.

---

# Slide 6 — Design: synthetic study (≈ 50 s)

In the synthetic study, training inputs come from a standard normal, and target inputs come from a normal shifted by δ: zero, which is our no-shift control, then 0.5, then 1.

The candidate models are polynomials of degree 1 to 10. Training sizes are 20, 40, and 80 points, with 300 repetitions per condition.

We use four regression functions. **Base** is a sine plus a line, which no polynomial represents exactly. **Noisy** is the same function with double the noise. **Cubic** and **Quintic** are true polynomials of degree 3 and 5. *(optional)* Quintic is there so that a criterion biased toward simple models can't look good by default.

Because we know both distributions, the importance weights are exact.

---

# Slide 7 — Design: real data, resources, ethics (≈ 55 s)

We also use three public UCI datasets, each with one input: shell weight to predict abalone rings, frequency to predict airfoil noise, and temperature to predict power-plant output.

We treat each dataset as a finite pool and create the shift by tilting the pool toward larger input values. The labels are real and unchanged. The weights are exact relative to the pool, not to any real-world population, and we say that clearly.

That gives seven settings with nine conditions each: **63 conditions**, 42 of them shifted.

Everything ran in Python on a laptop. The data are public, non-personal measurements with no human participants, so no ethics approval was needed. All outputs are saved, and the report's figures and tables are generated directly from them.

---

# Slide 8 — How we score a criterion (≈ 55 s)

Our main measure is the **regret ratio**. For each training sample, we divide the target error of the degree the criterion chose by the target error of the best of the ten degrees on that same sample. One means a perfect choice.

We report the **median** over 300 repetitions, because a high-degree polynomial occasionally produces a huge error that would dominate a mean. A median can hide exactly those failures, though, so we also report the **90th percentile**.

To compare two criteria, we use **paired bootstrap intervals**: each comparison comes out *better*, *worse*, or *inconclusive*. They are not corrected for multiple comparisons, so we read them as patterns.

Finally, **BESTFIX** is the best fixed degree chosen *in hindsight*. It's a reference point, not a method you could use.

---

# Slide 9 — Result 1: shift raises regret for every criterion (≈ 55 s)

First result: shift hurts everyone.

With no shift, VC and CV are almost always within a factor of 1.8 of the best degree. Under strong shift, in Base with 20 points, CV's regret rises from 1.5 to 4.6. In Noisy it goes from 1.3 to 2.1. The exception is Cubic, where the true model is in the candidate set and everything stays at 1.

Shift also widens the gap to the hindsight reference. In Base and Noisy, simply fixing the degree at 1 or 2 beats every criterion. But the same fixed degree 2 gives regret of **21 to 38** in Cubic.

So there is no safe fixed degree, which supports **H3**. Selecting from data is still necessary, and the question is which criterion to trust.

---

# Slide 10 — Result 2: exact weights don't rescue CV (≈ 1 min 5 s)

Second result: IWCV, even with exact weights, rarely changes the outcome.

Across the 42 shifted conditions, IWCV was better than CV in 2, worse in 4, and inconclusive in 36.

The difference shows up in the **tail**. In 32 of the 42 conditions, IWCV's 90th-percentile regret is higher than CV's. Look at Cubic with 80 points under strong shift: both medians are about 1, but the 90th percentile is about 21 for CV and over **1,200** for IWCV. IWCV picks degree 6 or higher in 19% of runs, CV in 9%, VC never.

Why? Under strong shift the weights keep only 42 to 51% of the sample. The largest weights sit on the largest inputs, which is exactly where high-degree fits diverge. A handful of points decide the score, and sometimes they make a wildly extrapolating model look best.

So **H1 is supported**: weighting makes the estimate unbiased, but at these sample sizes it mostly adds variance.

---

# Slide 11 — Result 3: VC wins, but not because of shift (≈ 1 min 30 s)

Third result, and the one that changed our interpretation.

VC was the criterion most often preferred. Under shift it beat CV in 19 of 42 conditions and lost in 6. But look at the no-shift control: **without any shift, VC already beats CV in 12 of 21 conditions.** In Base, the misspecified setting our hypothesis focused on, VC shows no gain at all. So **H2 is only partly supported, and not for the reason we stated.** VC's edge is not robustness to shift. It is better complexity control with small samples, which carries over under shift.

The mechanism is the shape of the VC penalty. With 20 points it multiplies the error by about 2.75 for a straight line and by about 43 for degree 10. So VC almost never picks an extrapolating degree. In Quintic with 80 points, all three criteria have median degree 5, yet the regrets are 1.15, 1.83, and 2.67. CV and IWCV put about a quarter of their choices on degree 6 or higher, and VC almost none.

The same steep penalty explains VC's failure. Power Plant needs degree 2 or 3, but VC picks a straight line in nearly half the runs, so it loses all six shifted comparisons to CV.

---

# Slide 12 — Conclusions and limitations (≈ 1 min)

To sum up.

**H1 holds:** importance weighting rarely changes the median and makes the worst cases worse.

**H2 only partly:** VC is the strongest criterion overall, but because of its built-in preference for simplicity, not because it handles shift. That same preference makes it underfit when the target needs moderate complexity.

**H3 holds:** the best fixed degree ranges from 1 to 5, and none is safe.

So our answer to the title question is that **it depends on whether a criterion's preference for simplicity matches the complexity the target region requires.** In practice: check the effective sample size before trusting IWCV, and report tail errors, not just medians.

Our limits: exact weights, Gaussian and tilt shifts, one input per real dataset, polynomial models only, and uncorrected intervals. Next steps are estimated weights, flattened weights, weighted fitting, and multivariate models.

Thank you. We're happy to take questions.

---

# QA PREP (3 minutes: keep answers to about 30 seconds)

**About the findings**

1. **If VC already wins without shift, is your title question still meaningful?**
   Yes. The question was which criterion to trust under shift, and the answer is "the one whose complexity control suits the target", not "the one designed for shift". The no-shift control is what let us see that. Without it we would have credited VC with shift robustness it does not have.

2. **IWCV is unbiased. Why would it do worse?**
   Unbiased means right on average, but selection takes the minimum over ten noisy scores. With an effective sample of about half of n, and with the biggest weights on exactly the points where high-degree fits explode, the noise occasionally makes a bad model look best. That shows up in the tail, not the median.

3. **Is "32 of 42" significant?**
   We didn't compute intervals for the 90th percentile; that comparison is descriptive. The pattern is consistent, and the individual cases are large (about 21 vs 1,228 in Cubic), but we don't claim formal significance.

4. **So should practitioners just use VC?**
   Not blindly. VC is a reasonable default when extrapolation is costly and samples are small, but Power Plant shows it underfits when moderate complexity is needed. Check it against a little target-like data if you can.

5. **Why does VC lose on Power Plant?**
   The relationship needs degree 2 or 3. VC's penalty at small n pushes it toward degree 1, which it picks in 47% of runs at n = 80 even though degree 1 was never the best there.

6. **Isn't BIC also conservative? Why doesn't it do as well?**
   BIC with the noise estimated from the same small sample beat CV in only 10 of 42 shifted conditions and lost in 15. With the *true* noise variance, BIC ties VC in most synthetic conditions, but that information isn't available in practice. Being conservative is not enough; the shape of the penalty matters.

**About the design**

7. **Why exact weights? Isn't that unrealistic?**
   It's deliberately the best case for IWCV. If it doesn't help with perfect weights, estimated weights, which add error, are unlikely to rescue it. Testing estimated weights is our first next step.

8. **Why polynomials only?**
   Complexity is explicit (the VC dimension is degree + 1), the data-generating process is known, and thousands of repetitions are cheap. That isolates the effect of the criterion. Extending to other model families is future work.

9. **Why medians, not means?**
   High-degree polynomials occasionally produce errors thousands of times larger than usual, so a mean would be decided by a few runs. Because medians can hide failures, we also report the 90th percentile.

10. **Did you correct for multiple comparisons?**
    No. The intervals are per-condition and the conditions share functions and datasets. We read patterns across many conditions rather than single intervals, and we say so in the limitations.

11. **Is the real-data shift realistic?**
    It's constructed: we tilt a finite pool toward larger inputs. The labels are real, and the weights are exact relative to that pool only. It tests the criteria on real input–output relationships, not on a naturally occurring shift.

12. **Why one input per real dataset?**
    To keep polynomial degree and VC complexity explicit, the same as in the synthetic study. Using every feature would change the model class. We don't claim multivariate results.

13. **Isn't BESTFIX unfair?**
    Yes, it uses hindsight, which is why it's a reference and not a competitor. Its job is to show that no single degree is safe.

**About the literature**

14. **How is this different from Cherkassky & Ma (2003)?**
    They compared VC, AIC, and BIC on data without shift. We add covariate shift, CV and IWCV, small samples, a no-shift control, and the selected-degree analysis.

15. **What about AWSRM, domain generalization, or DRO?**
    Those methods are about *training* robust models under shift. We study *choosing* model complexity under shift. Even a robust learner needs complexity and hyperparameters chosen, so the two problems complement each other. *(We didn't review AWSRM in detail, so don't go further than this.)*

16. **Why not shift-aware information criteria?**
    They exist (Shimodaira 2000; Sugiyama & Müller 2005) and are a natural next step. We kept to the classical criteria that practitioners actually use by default.

17. **Does the project need ethics approval?**
    No. Public, non-personal measurement data, no human participants.

**One-sentence defense if relevance is challenged:**
"Even the most robust learner still needs someone to choose its complexity, and we show that under small-sample shift the usual fix, importance weighting, mostly adds risk, while what actually helps is a complexity penalty that matches the problem."
