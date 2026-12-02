#!/usr/bin/env python3
"""
Which model-selection criterion survives covariate shift?  (synthetic experiment, v2)

Setup
  y = f(x) + noise,  f(x) = sin(1.5 x) + 0.3 x     (not a polynomial -> misspecified)
  train x ~ N(0, 1);  test x ~ N(delta, 1)          (delta = shift strength, 0 = control)
  importance weight w(x) = N(x; delta, 1) / N(x; 0, 1)  (exact, known by construction)
  candidates: polynomial regression, degrees 1..MAX_DEG

Criteria (each picks a degree from the training sample only)
  AIC, AICc, BIC      : Gaussian-likelihood forms, n ln(RSS/n) + penalty (noise estimated implicitly)
  AIC_add, BIC_add    : the lecture's additive forms, R_emp + 2(d/n)s^2 and R_emp + ln(n)(d/n)s^2,
                        with KNOWN noise variance s^2 (as in Cherkassky & Ma 2003, Lecture Set 4, slide 53)
  VC                  : practical VC bound (Lecture Set 4, slide 35)
  CV, IWCV            : 5-fold and 5-fold importance-weighted cross-validation

Evaluation, per repetition
  oracle = candidate with the lowest MSE on a large shifted test set
  regret ratio = MSE(selected) / MSE(oracle)          (primary; noisy test targets)
  also reported: ratio against the noise-free target f(x) ("excess" version), hit rate

Outputs (in --out directory)
  raw.csv, summary.csv, median_ci.csv, paired_vs_baselines.csv, ess.csv,
  fig_regret_vs_shift.png, fig_ess.png

Usage
  python model_selection_experiment.py --reps 300
  python model_selection_experiment.py --quick          # tiny smoke test

NOTE: vc_penalized() matches Lecture Set 4, slide 35.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from numpy.polynomial import legendre as L
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------- config
MAX_DEG = 10
SIGMA_NOISE = 0.3
N_TEST = 5000
SIZES = [20, 40, 80]
SHIFTS = [0.0, 0.5, 1.0]          # 0 = no-shift control; edit to e.g. [0, 0.5, 1.0, 1.5]
N_FOLDS = 5
CRITERIA = ["AIC", "AICc", "BIC", "AIC_add", "BIC_add", "VC", "CV", "IWCV"]
N_BOOT = 2000

# pairs (A, B): reports median(log ratio_A) - median(log ratio_B), paired over repetitions
PAIRS = [("IWCV", "CV"), ("VC", "CV"), ("BIC", "CV"), ("VC", "BIC"),
         ("VC", "IWCV"), ("AICc", "AIC"), ("BIC", "AIC"),
         ("VC", "BIC_add"), ("VC", "AIC_add"), ("BIC_add", "BIC"), ("BIC_add", "CV")]


# ----------------------------------------------------------------------------- data/model
def f_true(x):
    return np.sin(1.5 * x) + 0.3 * x


def weight(x, delta):
    """N(x; delta, 1) / N(x; 0, 1)"""
    return np.exp(delta * x - 0.5 * delta ** 2)


def design(x, deg):
    # Legendre basis on x/4 for numerical stability (same function space as monomials)
    return L.legvander(x / 4.0, deg)


def fit(x, y, deg):
    coef, *_ = np.linalg.lstsq(design(x, deg), y, rcond=None)
    return coef


def predict(coef, x):
    return design(x, len(coef) - 1) @ coef


# ----------------------------------------------------------------------------- criteria
def vc_penalized(rss, n, h):
    """Practical VC bound, Lecture Set 4 slide 35 (verified against the slide):
    R(h) <= R_emp(h) * (1 - sqrt(h/n - (h/n) ln(h/n) + ln n / (2n)))_+^(-1),  h = degree + 1."""
    p = h / n
    denom = 1.0 - np.sqrt(p - p * np.log(p) + np.log(n) / (2.0 * n))
    return np.inf if denom <= 0 else (rss / n) / denom


def aicc_penalty(n, k):
    return np.inf if n - k - 1 <= 0 else 2.0 * k * (k + 1) / (n - k - 1)


def kfold_scores(x, y, w, deg, rng):
    """Returns (CV MSE, importance-weighted CV MSE) using the same folds."""
    n = len(x)
    idx = rng.permutation(n)
    folds = np.array_split(idx, N_FOLDS)
    cv = iwcv = 0.0
    for val in folds:
        tr = np.setdiff1d(idx, val)
        loss = (y[val] - predict(fit(x[tr], y[tr], deg), x[val])) ** 2
        cv += loss.sum()
        iwcv += (w[val] * loss).sum()
    return cv / n, iwcv / n


def select_degrees(x, y, w, rng):
    n = len(x)
    scores = {c: [] for c in CRITERIA}
    for deg in range(1, MAX_DEG + 1):
        k = deg + 1
        rss = max(float(np.sum((y - predict(fit(x, y, deg), x)) ** 2)), 1e-12)
        base = n * np.log(rss / n)
        scores["AIC"].append(base + 2 * k)
        scores["AICc"].append(base + 2 * k + aicc_penalty(n, k))
        scores["BIC"].append(base + k * np.log(n))
        r_emp = rss / n
        scores["AIC_add"].append(r_emp + 2.0 * (k / n) * SIGMA_NOISE ** 2)
        scores["BIC_add"].append(r_emp + np.log(n) * (k / n) * SIGMA_NOISE ** 2)
        scores["VC"].append(vc_penalized(rss, n, k))
        cv, iwcv = kfold_scores(x, y, w, deg, rng)
        scores["CV"].append(cv)
        scores["IWCV"].append(iwcv)
    return {c: int(np.argmin(s)) + 1 for c, s in scores.items()}


# ----------------------------------------------------------------------------- experiment
def run_experiment(reps, seed):
    rows, ess_rows = [], []
    t0 = time.time()
    for di, delta in enumerate(SHIFTS):
        rng_te = np.random.default_rng([seed, 999, di])
        x_te = rng_te.normal(delta, 1.0, N_TEST)
        y_te = f_true(x_te) + rng_te.normal(0, SIGMA_NOISE, N_TEST)   # noisy target
        f_te = f_true(x_te)                                           # noise-free target
        for ni, n in enumerate(SIZES):
            rng = np.random.default_rng([seed, di, ni])
            for r in range(reps):
                x = rng.normal(0.0, 1.0, n)
                y = f_true(x) + rng.normal(0, SIGMA_NOISE, n)
                w = weight(x, delta)
                ess_rows.append({"delta": delta, "n": n, "rep": r,
                                 "ess_frac": w.sum() ** 2 / (w ** 2).sum() / n})

                preds = [predict(fit(x, y, d), x_te) for d in range(1, MAX_DEG + 1)]
                mse = np.array([np.mean((y_te - p) ** 2) for p in preds])
                mse_f = np.array([np.mean((f_te - p) ** 2) for p in preds])
                o_deg = int(np.argmin(mse)) + 1

                for c, d in select_degrees(x, y, w, rng).items():
                    rows.append({
                        "delta": delta, "n": n, "rep": r, "criterion": c, "deg": d,
                        "oracle_deg": o_deg, "hit": int(d == o_deg),
                        "mse": mse[d - 1], "ratio": mse[d - 1] / mse.min(),
                        "mse_f": mse_f[d - 1], "ratio_f": mse_f[d - 1] / mse_f.min(),
                    })
            print(f"  done delta={delta}, n={n}  ({time.time() - t0:.0f}s elapsed)", flush=True)
    df = pd.DataFrame(rows)
    df["log_ratio"] = np.log(df["ratio"])
    df["log_ratio_f"] = np.log(df["ratio_f"])
    return df, pd.DataFrame(ess_rows)


# ----------------------------------------------------------------------------- statistics
def summarize(df):
    g = df.groupby(["delta", "n", "criterion"])
    out = g.agg(
        median_ratio=("ratio", "median"),
        p75_ratio=("ratio", lambda s: s.quantile(0.75)),
        p90_ratio=("ratio", lambda s: s.quantile(0.90)),
        geo_mean_ratio=("log_ratio", lambda s: float(np.exp(s.mean()))),
        median_ratio_f=("ratio_f", "median"),
        hit_rate=("hit", "mean"),
        median_mse=("mse", "median"),
        median_deg=("deg", "median"),
    ).reset_index()
    out["criterion"] = pd.Categorical(out["criterion"], CRITERIA, ordered=True)
    return out.sort_values(["delta", "n", "criterion"]).reset_index(drop=True)


def boot_median_ci(x, rng, B=N_BOOT):
    idx = rng.integers(0, len(x), (B, len(x)))
    meds = np.median(x[idx], axis=1)
    return np.percentile(meds, [2.5, 97.5])


def median_cis(df, seed):
    rng = np.random.default_rng([seed, 12345])
    rows = []
    for (delta, n, c), sub in df.groupby(["delta", "n", "criterion"]):
        x = sub.sort_values("rep")["ratio"].to_numpy()
        lo, hi = boot_median_ci(np.log(x), rng)
        rows.append({"delta": delta, "n": n, "criterion": c,
                     "median_ratio": float(np.median(x)),
                     "ci_lo": float(np.exp(lo)), "ci_hi": float(np.exp(hi))})
    return pd.DataFrame(rows)


def paired_comparisons(df, seed):
    """Paired bootstrap over repetitions of median(log ratio_A) - median(log ratio_B).
    exp(diff) < 1 means A has lower regret than B."""
    rng = np.random.default_rng([seed, 54321])
    wide = df.pivot_table(index=["delta", "n", "rep"], columns="criterion", values="log_ratio")
    rows = []
    for (delta, n), sub in wide.groupby(level=["delta", "n"]):
        m = len(sub)
        idx = rng.integers(0, m, (N_BOOT, m))
        for a, b in PAIRS:
            xa, xb = sub[a].to_numpy(), sub[b].to_numpy()
            diffs = np.median(xa[idx], axis=1) - np.median(xb[idx], axis=1)
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            est = float(np.median(xa) - np.median(xb))
            rows.append({"delta": delta, "n": n, "A": a, "B": b,
                         "factor_A_over_B": float(np.exp(est)),
                         "ci_lo": float(np.exp(lo)), "ci_hi": float(np.exp(hi)),
                         "ci_excludes_1": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures
def fig_regret(ci, path):
    fig, axes = plt.subplots(1, len(SIZES), figsize=(5 * len(SIZES), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    offsets = np.linspace(-0.04, 0.04, len(CRITERIA))
    for ax, n in zip(axes, SIZES):
        for off, c in zip(offsets, CRITERIA):
            s = ci[(ci.n == n) & (ci.criterion == c)].sort_values("delta")
            yerr = np.vstack([s.median_ratio - s.ci_lo, s.ci_hi - s.median_ratio])
            ax.errorbar(s.delta + off, s.median_ratio, yerr=yerr, marker="o", ms=4,
                        capsize=2, lw=1.2, label=c)
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.9)
        ax.set_title(f"n = {n}")
        ax.set_xlabel("shift strength (delta)")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("median regret ratio (95% bootstrap CI)")
    axes[-1].legend(fontsize=8, ncol=2)
    fig.suptitle("Selected-model test MSE relative to best candidate (1 = optimal)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_ess(ess, path):
    fig, ax = plt.subplots(figsize=(5, 3.8))
    for n in SIZES:
        s = ess[ess.n == n].sort_values("delta")
        ax.plot(s.delta, s.ess_frac, marker="o", label=f"n = {n}")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("shift strength (delta)")
    ax.set_ylabel("Kish effective sample size / n")
    ax.set_title("Importance-weight concentration")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=300, help="repetitions per (delta, n) cell")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="smoke test: 20 reps")
    args = ap.parse_args()
    reps = 20 if args.quick else args.reps
    os.makedirs(args.out, exist_ok=True)

    print(f"Running {reps} reps x {len(SHIFTS)} shifts x {len(SIZES)} sizes ...")
    df, ess_raw = run_experiment(reps, args.seed)

    summary = summarize(df)
    ci = median_cis(df, args.seed)
    paired = paired_comparisons(df, args.seed)
    ess = ess_raw.groupby(["delta", "n"])["ess_frac"].mean().round(3).reset_index()

    df.to_csv(f"{args.out}/raw.csv", index=False)
    summary.to_csv(f"{args.out}/summary.csv", index=False)
    ci.to_csv(f"{args.out}/median_ci.csv", index=False)
    paired.to_csv(f"{args.out}/paired_vs_baselines.csv", index=False)
    ess.to_csv(f"{args.out}/ess.csv", index=False)
    fig_regret(ci, f"{args.out}/fig_regret_vs_shift.png")
    fig_ess(ess_raw.groupby(["delta", "n"])["ess_frac"].mean().reset_index(),
            f"{args.out}/fig_ess.png")

    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 30)
    print("\nKish effective sample size (fraction of n):")
    print(ess.pivot(index="delta", columns="n", values="ess_frac"))
    print("\nMedian regret ratio (rows: delta, n; columns: criterion):")
    print(summary.pivot_table(index=["delta", "n"], columns="criterion",
                              values="median_ratio", observed=True).round(2))
    print("\nPaired comparisons where the 95% CI excludes 1 "
          "(factor < 1 => A has lower regret than B):")
    sig = paired[paired.ci_excludes_1].round(3)
    print(sig.to_string(index=False) if len(sig) else "  none")
    print(f"\nFiles written to ./{args.out}/")


if __name__ == "__main__":
    main()
