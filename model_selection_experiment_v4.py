#!/usr/bin/env python3
"""
Which model-selection criterion survives covariate shift?  (synthetic experiment, v4)

v4 = v3 + a FIXED-DEGREE BASELINE ("BESTFIX"): for every (delta, n) cell, the single polynomial
degree that has the lowest median regret *in hindsight*. It uses information no real selector has,
so it is a conservative reference: if a criterion cannot beat BESTFIX, selecting adds no value
over simply fixing a sensible degree. The full table of fixed-degree regrets is saved too.

Setup
  y = f(x) + noise;  train x ~ N(0, 1);  test x ~ N(delta, 1)   (delta = shift, 0 = control)
  importance weight w(x) = N(x; delta, 1) / N(x; 0, 1)           (exact, known by construction)
  candidates: polynomial regression, degrees 1..MAX_DEG

Scenarios: base (sine+linear, sd 0.3), cubic (well specified, sd 0.3), noisy (base target, sd 0.6),
           quintic (0.05x^5-0.3x^3+0.5x, sd 0.3: true degree 5, so a fixed degree 2 or 3 should fail)

Criteria (each picks a degree from the training sample only)
  AIC, AICc, BIC      Gaussian-likelihood forms                        [extra baselines]
  AIC_add, BIC_add    lecture's additive forms, KNOWN noise variance   (Lecture Set 4, slides 52-53)
  AIC_est, BIC_est    additive forms, noise ESTIMATED per model: s^2 = R_emp * n/(n-d)  (slide 53)
  VC                  practical VC bound                               (Lecture Set 4, slide 35)
  CV, IWCV            5-fold and 5-fold importance-weighted cross-validation
  BESTFIX             best fixed degree in hindsight (reference only)

Usage
  python model_selection_experiment_v4.py --scenario all --reps 300
  python model_selection_experiment_v4.py --scenario base --reps 300
  python model_selection_experiment_v4.py --quick          # tiny smoke test (base, 20 reps)

Outputs: <out>/<scenario>/{raw,summary,median_ci,paired_vs_baselines,ess,fixed_degree_table}.csv
         + two figures; <out>/robustness_table.csv when several scenarios are run.
Default output folder is results_v4 (earlier result folders are left untouched).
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
N_TEST = 5000
SIZES = [20, 40, 80]
SHIFTS = [0.0, 0.5, 1.0]          # 0 = no-shift control
N_FOLDS = 5
N_BOOT = 2000

CRITERIA = ["AIC", "AICc", "BIC", "AIC_add", "BIC_add", "AIC_est", "BIC_est", "VC", "CV", "IWCV"]
ALL_CRITERIA = CRITERIA + ["BESTFIX"]
MAIN_CRITERIA = ["AIC_add", "BIC_add", "AIC_est", "BIC_est", "VC", "CV", "IWCV", "BESTFIX"]

SCENARIOS = {
    "base":  {"target": "sine_lin", "sigma": 0.3},
    "cubic": {"target": "cubic",    "sigma": 0.3},
    "noisy": {"target": "sine_lin", "sigma": 0.6},
    "quintic": {"target": "quintic", "sigma": 0.3},   # true degree 5: a fixed low degree should fail here
}
TARGETS = {
    "sine_lin": lambda x: np.sin(1.5 * x) + 0.3 * x,
    "cubic":    lambda x: 0.3 * x ** 3 - 0.5 * x,
    "quintic":  lambda x: 0.05 * x ** 5 - 0.3 * x ** 3 + 0.5 * x,
}

# pairs (A, B): median(log ratio_A) - median(log ratio_B), paired over repetitions
PAIRS = [("IWCV", "CV"), ("VC", "CV"), ("VC", "IWCV"),
         ("VC", "BIC_add"), ("VC", "AIC_add"), ("VC", "BIC_est"), ("VC", "AIC_est"),
         ("BIC_est", "CV"), ("BIC_add", "CV"), ("BIC_est", "BIC_add"),
         ("AICc", "AIC"), ("BIC", "AIC"),
         ("VC", "BESTFIX"), ("CV", "BESTFIX"), ("IWCV", "BESTFIX"),
         ("BIC_add", "BESTFIX"), ("BIC_est", "BESTFIX")]

_f = TARGETS["sine_lin"]       # current scenario (set by configure())
_sigma = 0.3


def configure(name):
    global _f, _sigma
    _f = TARGETS[SCENARIOS[name]["target"]]
    _sigma = SCENARIOS[name]["sigma"]


# ----------------------------------------------------------------------------- data/model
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
    """Practical VC bound, Lecture Set 4 slide 35:
    R(h) <= R_emp(h) * (1 - sqrt(h/n - (h/n) ln(h/n) + ln n / (2n)))_+^(-1),  h = degree + 1."""
    p = h / n
    denom = 1.0 - np.sqrt(p - p * np.log(p) + np.log(n) / (2.0 * n))
    return np.inf if denom <= 0 else (rss / n) / denom


def aicc_penalty(n, k):
    return np.inf if n - k - 1 <= 0 else 2.0 * k * (k + 1) / (n - k - 1)


def kfold_scores(x, y, w, deg, rng):
    """(CV MSE, importance-weighted CV MSE) using the same folds."""
    n = len(x)
    idx = rng.permutation(n)
    cv = iwcv = 0.0
    for val in np.array_split(idx, N_FOLDS):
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
        r_emp = rss / n
        base = n * np.log(r_emp)
        scores["AIC"].append(base + 2 * k)
        scores["AICc"].append(base + 2 * k + aicc_penalty(n, k))
        scores["BIC"].append(base + k * np.log(n))
        scores["AIC_add"].append(r_emp + 2.0 * (k / n) * _sigma ** 2)
        scores["BIC_add"].append(r_emp + np.log(n) * (k / n) * _sigma ** 2)
        if n - k > 0:
            s2_hat = r_emp * n / (n - k)
            scores["AIC_est"].append(r_emp + 2.0 * (k / n) * s2_hat)
            scores["BIC_est"].append(r_emp + np.log(n) * (k / n) * s2_hat)
        else:
            scores["AIC_est"].append(np.inf)
            scores["BIC_est"].append(np.inf)
        scores["VC"].append(vc_penalized(rss, n, k))
        cv, iwcv = kfold_scores(x, y, w, deg, rng)
        scores["CV"].append(cv)
        scores["IWCV"].append(iwcv)
    return {c: int(np.argmin(s)) + 1 for c, s in scores.items()}


# ----------------------------------------------------------------------------- fixed-degree baseline
def add_bestfix(df, fixed):
    """Append 'BESTFIX' rows: per (delta, n) cell, the fixed degree with the lowest median
    log-regret, using that degree's per-repetition results. `fixed` has one row per
    (delta, n, rep, deg) with columns oracle_deg, mse, ratio (+ optionally mse_f, ratio_f)."""
    fixed = fixed.copy()
    fixed["_lr"] = np.log(fixed["ratio"])
    med = fixed.groupby(["delta", "n", "deg"])["_lr"].median().reset_index()
    best = med.loc[med.groupby(["delta", "n"])["_lr"].idxmin(), ["delta", "n", "deg"]]
    best = best.rename(columns={"deg": "best_deg"})
    bf = fixed.merge(best, on=["delta", "n"])
    bf = bf[bf["deg"] == bf["best_deg"]].copy()
    bf["criterion"] = "BESTFIX"
    bf["hit"] = (bf["deg"] == bf["oracle_deg"]).astype(int)
    keep = [c for c in df.columns if c in bf.columns]
    return pd.concat([df, bf[keep]], ignore_index=True)


def fixed_degree_table(fixed):
    t = fixed.groupby(["delta", "n", "deg"])["ratio"].median().unstack("deg").round(2)
    t.columns = [f"deg{c}" for c in t.columns]
    return t.reset_index()


# ----------------------------------------------------------------------------- experiment
def run_experiment(reps, seed, sidx):
    rows, ess_rows, fixed_rows = [], [], []
    t0 = time.time()
    for di, delta in enumerate(SHIFTS):
        rng_te = np.random.default_rng([seed, sidx, 999, di])
        x_te = rng_te.normal(delta, 1.0, N_TEST)
        f_te = _f(x_te)                                              # noise-free target
        y_te = f_te + rng_te.normal(0, _sigma, N_TEST)               # noisy target
        for ni, n in enumerate(SIZES):
            rng = np.random.default_rng([seed, sidx, di, ni])
            for r in range(reps):
                x = rng.normal(0.0, 1.0, n)
                y = _f(x) + rng.normal(0, _sigma, n)
                w = weight(x, delta)
                ess_rows.append({"delta": delta, "n": n, "rep": r,
                                 "ess_frac": w.sum() ** 2 / (w ** 2).sum() / n})
                preds = [predict(fit(x, y, d), x_te) for d in range(1, MAX_DEG + 1)]
                mse = np.array([np.mean((y_te - p) ** 2) for p in preds])
                mse_f = np.array([np.mean((f_te - p) ** 2) for p in preds])
                o_deg = int(np.argmin(mse)) + 1
                for d in range(1, MAX_DEG + 1):
                    fixed_rows.append({
                        "delta": delta, "n": n, "rep": r, "deg": d, "oracle_deg": o_deg,
                        "mse": mse[d - 1], "ratio": mse[d - 1] / mse.min(),
                        "mse_f": mse_f[d - 1], "ratio_f": mse_f[d - 1] / mse_f.min()})
                for c, d in select_degrees(x, y, w, rng).items():
                    rows.append({
                        "delta": delta, "n": n, "rep": r, "criterion": c, "deg": d,
                        "oracle_deg": o_deg, "hit": int(d == o_deg),
                        "mse": mse[d - 1], "ratio": mse[d - 1] / mse.min(),
                        "mse_f": mse_f[d - 1], "ratio_f": mse_f[d - 1] / mse_f.min()})
            print(f"    done delta={delta}, n={n}  ({time.time() - t0:.0f}s)", flush=True)
    fixed = pd.DataFrame(fixed_rows)
    df = add_bestfix(pd.DataFrame(rows), fixed)
    df["log_ratio"] = np.log(df["ratio"])
    return df, pd.DataFrame(ess_rows), fixed


# ----------------------------------------------------------------------------- statistics
def summarize(df, order=None):
    agg = dict(
        median_ratio=("ratio", "median"),
        p75_ratio=("ratio", lambda s: s.quantile(0.75)),
        p90_ratio=("ratio", lambda s: s.quantile(0.90)),
        geo_mean_ratio=("log_ratio", lambda s: float(np.exp(s.mean()))),
        hit_rate=("hit", "mean"),
        median_mse=("mse", "median"),
        median_deg=("deg", "median"),
    )
    if "ratio_f" in df.columns:
        agg["median_ratio_f"] = ("ratio_f", "median")
    out = df.groupby(["delta", "n", "criterion"]).agg(**agg).reset_index()
    out["criterion"] = pd.Categorical(out["criterion"], order or ALL_CRITERIA, ordered=True)
    return out.sort_values(["delta", "n", "criterion"]).reset_index(drop=True)


def median_cis(df, seed):
    rng = np.random.default_rng([seed, 12345])
    rows = []
    for (delta, n, c), sub in df.groupby(["delta", "n", "criterion"]):
        lx = np.log(sub.sort_values("rep")["ratio"].to_numpy())
        idx = rng.integers(0, len(lx), (N_BOOT, len(lx)))
        lo, hi = np.percentile(np.median(lx[idx], axis=1), [2.5, 97.5])
        rows.append({"delta": delta, "n": n, "criterion": c,
                     "median_ratio": float(np.exp(np.median(lx))),
                     "ci_lo": float(np.exp(lo)), "ci_hi": float(np.exp(hi))})
    return pd.DataFrame(rows)


def paired_comparisons(df, seed, pairs=None):
    """Paired bootstrap over repetitions of median(log ratio_A) - median(log ratio_B).
    factor < 1 means A has lower regret than B."""
    pairs = pairs or PAIRS
    rng = np.random.default_rng([seed, 54321])
    wide = df.pivot_table(index=["delta", "n", "rep"], columns="criterion", values="log_ratio")
    rows = []
    for (delta, n), sub in wide.groupby(level=["delta", "n"]):
        m = len(sub)
        idx = rng.integers(0, m, (N_BOOT, m))
        for a, b in pairs:
            if a not in sub.columns or b not in sub.columns:
                continue
            xa, xb = sub[a].to_numpy(), sub[b].to_numpy()
            diffs = np.median(xa[idx], axis=1) - np.median(xb[idx], axis=1)
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            rows.append({"delta": delta, "n": n, "A": a, "B": b,
                         "factor_A_over_B": float(np.exp(np.median(xa) - np.median(xb))),
                         "ci_lo": float(np.exp(lo)), "ci_hi": float(np.exp(hi)),
                         "ci_excludes_1": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures
def fig_regret(ci, path, title, criteria=None, sizes=None, xlabel="shift strength (delta)"):
    criteria = criteria or MAIN_CRITERIA
    sizes = sizes or SIZES
    fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    offsets = np.linspace(-0.05, 0.05, len(criteria))
    for ax, n in zip(axes, sizes):
        for off, c in zip(offsets, criteria):
            s = ci[(ci.n == n) & (ci.criterion == c)].sort_values("delta")
            if s.empty:
                continue
            yerr = np.vstack([s.median_ratio - s.ci_lo, s.ci_hi - s.median_ratio])
            style = dict(color="black", ls="--", marker="s") if c == "BESTFIX" else dict(marker="o")
            ax.errorbar(s.delta + off, s.median_ratio, yerr=yerr, ms=4, capsize=2, lw=1.2,
                        label=c, **style)
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.9)
        ax.set_title(f"n = {n}")
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("median regret ratio (95% bootstrap CI)")
    axes[-1].legend(fontsize=8, ncol=2)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_ess(ess, path, sizes=None, xlabel="shift strength (delta)"):
    sizes = sizes or SIZES
    fig, ax = plt.subplots(figsize=(5, 3.8))
    for n in sizes:
        s = ess[ess.n == n].sort_values("delta")
        ax.plot(s.delta, s.ess_frac, marker="o", label=f"n = {n}")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Kish effective sample size / n")
    ax.set_title("Importance-weight concentration")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def run_scenario(name, sidx, reps, seed, out_root):
    configure(name)
    out = os.path.join(out_root, name)
    os.makedirs(out, exist_ok=True)
    print(f"\n=== scenario '{name}': target={SCENARIOS[name]['target']}, "
          f"noise sd={SCENARIOS[name]['sigma']}, {reps} reps ===")
    df, ess_raw, fixed = run_experiment(reps, seed, sidx)
    summary = summarize(df)
    ci = median_cis(df, seed)
    paired = paired_comparisons(df, seed)
    ess = ess_raw.groupby(["delta", "n"])["ess_frac"].mean().round(3).reset_index()

    df.to_csv(f"{out}/raw.csv", index=False)
    summary.to_csv(f"{out}/summary.csv", index=False)
    ci.to_csv(f"{out}/median_ci.csv", index=False)
    paired.to_csv(f"{out}/paired_vs_baselines.csv", index=False)
    ess.to_csv(f"{out}/ess.csv", index=False)
    fixed_degree_table(fixed).to_csv(f"{out}/fixed_degree_table.csv", index=False)
    fig_regret(ci, f"{out}/fig_regret_vs_shift.png",
               f"Scenario '{name}': selected-model test MSE / best candidate (1 = optimal)")
    fig_ess(ess, f"{out}/fig_ess.png")

    pd.set_option("display.width", 170)
    pd.set_option("display.max_columns", 30)
    print("Median regret ratio (main criteria; BESTFIX = best fixed degree in hindsight):")
    print(summary.pivot_table(index=["delta", "n"], columns="criterion", values="median_ratio",
                              observed=True)[MAIN_CRITERIA].round(2))
    return summary, paired


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="all", choices=["all"] + list(SCENARIOS))
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results_v4")
    ap.add_argument("--quick", action="store_true", help="smoke test: base scenario, 20 reps")
    args = ap.parse_args()

    names = ["base"] if args.quick else (list(SCENARIOS) if args.scenario == "all" else [args.scenario])
    reps = 20 if args.quick else args.reps
    os.makedirs(args.out, exist_ok=True)

    all_summ = []
    for name in names:
        summ, _ = run_scenario(name, list(SCENARIOS).index(name), reps, args.seed, args.out)
        summ.insert(0, "scenario", name)
        all_summ.append(summ)
    if len(all_summ) > 1:
        pd.concat(all_summ).to_csv(f"{args.out}/robustness_table.csv", index=False)
        print(f"\nWrote {args.out}/robustness_table.csv")
    print(f"\nFiles written to ./{args.out}/")


if __name__ == "__main__":
    main()
