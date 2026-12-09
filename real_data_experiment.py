#!/usr/bin/env python3
"""
Real-data version of the model-selection-under-covariate-shift experiment.

Idea
  Treat the dataset as a finite POPULATION (the "pool") of N rows with one input x and a target y.
  Source distribution : uniform over the pool.            (training samples of size n are drawn
                                                           uniformly, without replacement)
  Target distribution : the pool tilted by exp(lambda*t),  t = rank-based NORMAL SCORE of x
                        (a monotone transform of x with a standard-normal marginal), so lambda
                        means the same as the Gaussian mean shift in the synthetic study
                        (effective sample size of the tilted pool is about exp(-lambda^2)).
                        lambda = 0 is the no-shift control; larger lambda moves the target
                        toward large x, whatever the shape of x's distribution.
  Because both distributions are defined on the pool, the importance weights are EXACT relative
  to the pool:  w_i = exp(lambda t_i) / mean_j exp(lambda t_j).
  P(y | x) is untouched (labels are real); only the distribution of x changes.
  Target risk of a fitted model = tilt-weighted MSE over the pool rows NOT in the training sample.
  Assumption to state on a slide: weights are exact for this finite-pool experiment, not for any
  real-world population.

Model: polynomial regression of y on x, degrees 1..10 (same machinery as the synthetic study).
Criteria: AIC, AICc, BIC (likelihood forms), AIC_est, BIC_est (lecture's additive forms, noise
  estimated per model), VC (slide 35), CV, IWCV, plus BESTFIX (best fixed degree in hindsight).
  The known-noise forms (AIC_add, BIC_add) are omitted: noise is unknown on real data.

Usage
  python real_data_experiment.py --data data/Concrete_Data.xls --x age --y strength --diagnose
  python real_data_experiment.py --data data/Concrete_Data.xls --x age --y strength --reps 300 --name concrete_age
  python real_data_experiment.py --uci 1 --x shell --y rings --reps 300 --name abalone_shell
  python real_data_experiment.py --data data/airfoil_self_noise.dat --x frequency --y sound_pressure_level
  python real_data_experiment.py --data pool.csv --x x --y y --quick

  --x / --y accept a column name, a unique case-insensitive substring, or a column index.
  --uci ID downloads from the UCI repository (pip install ucimlrepo; needs internet);
  reading .xls files needs: pip install xlrd openpyxl

Run --diagnose first and LOOK at diagnostic.png: you want a visibly curved relationship (so a
polynomial family is misspecified) and an effective sample size that is not tiny at your largest
lambda.

Requires model_selection_experiment_v4.py in the same folder.
"""
import argparse
import os
from statistics import NormalDist

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import model_selection_experiment_v4 as ms

REAL_CRITERIA = ["AIC", "AICc", "BIC", "AIC_est", "BIC_est", "VC", "CV", "IWCV"]
MAIN_REAL = ["BIC", "AIC_est", "BIC_est", "VC", "CV", "IWCV", "BESTFIX"]
PAIRS_REAL = [("IWCV", "CV"), ("VC", "CV"), ("VC", "IWCV"), ("VC", "BIC_est"), ("VC", "AIC_est"),
              ("VC", "BIC"), ("BIC", "CV"), ("BIC_est", "CV"), ("AICc", "AIC"), ("BIC", "AIC"),
              ("VC", "BESTFIX"), ("CV", "BESTFIX"), ("IWCV", "BESTFIX"), ("BIC", "BESTFIX"),
              ("BIC_est", "BESTFIX")]


# ----------------------------------------------------------------------------- helpers
def normal_scores(v):
    """Rank-based normal scores (average ranks for ties)."""
    r = pd.Series(v).rank(method="average").to_numpy()
    u = (r - 0.5) / len(v)
    nd = NormalDist()
    return np.array([nd.inv_cdf(t) for t in u])


# ----------------------------------------------------------------------------- data loading
def find_col(df, key):
    cols = list(df.columns)
    if str(key).lstrip("-").isdigit():
        return cols[int(key)]
    if key in cols:
        return key
    hits = [c for c in cols if str(key).lower() in str(c).lower()]
    if len(hits) == 1:
        return hits[0]
    raise SystemExit(f"Column '{key}' matched {len(hits)} columns. Available columns:\n  "
                     + "\n  ".join(map(str, cols)))


def load_pool(args):
    if args.uci is not None:
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=args.uci)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    elif args.data.lower().endswith((".xls", ".xlsx")):
        df = pd.read_excel(args.data)
    elif args.data.lower().endswith(".dat"):
        df = pd.read_csv(args.data, sep=r"\s+", header=None)
        if os.path.basename(args.data).lower() == "airfoil_self_noise.dat":
            df.columns = [
                "frequency", "angle_of_attack", "chord_length",
                "free_stream_velocity", "suction_side_displacement",
                "sound_pressure_level",
            ]
    else:
        df = pd.read_csv(args.data)
    xc, yc = find_col(df, args.x), find_col(df, args.y)
    sub = df[[xc, yc]].apply(pd.to_numeric, errors="coerce").dropna()
    if args.logx:
        sub = sub[sub[xc] > 0].copy()
        sub[xc] = np.log(sub[xc])
        print("x log-transformed (rows with x <= 0 dropped)")
    print(f"Pool: {len(sub)} rows;  x = '{xc}',  y = '{yc}'")
    return sub[xc].to_numpy(float), sub[yc].to_numpy(float), xc, yc


# ----------------------------------------------------------------------------- criteria
def select_degrees(x, y, w, rng):
    n = len(x)
    scores = {c: [] for c in REAL_CRITERIA}
    for deg in range(1, ms.MAX_DEG + 1):
        k = deg + 1
        rss = max(float(np.sum((y - ms.predict(ms.fit(x, y, deg), x)) ** 2)), 1e-12)
        r_emp = rss / n
        base = n * np.log(r_emp)
        scores["AIC"].append(base + 2 * k)
        scores["AICc"].append(base + 2 * k + ms.aicc_penalty(n, k))
        scores["BIC"].append(base + k * np.log(n))
        if n - k > 0:
            s2 = r_emp * n / (n - k)
            scores["AIC_est"].append(r_emp + 2.0 * (k / n) * s2)
            scores["BIC_est"].append(r_emp + np.log(n) * (k / n) * s2)
        else:
            scores["AIC_est"].append(np.inf)
            scores["BIC_est"].append(np.inf)
        scores["VC"].append(ms.vc_penalized(rss, n, k))
        cv, iwcv = ms.kfold_scores(x, y, w, deg, rng)
        scores["CV"].append(cv)
        scores["IWCV"].append(iwcv)
    return {c: int(np.argmin(s)) + 1 for c, s in scores.items()}


# ----------------------------------------------------------------------------- experiment
def run(px, py, shifts, sizes, reps, seed):
    N = len(px)
    z = (px - px.mean()) / px.std()          # model input
    t_ns = normal_scores(px)                 # used only to define the shift
    rows, ess_rows, fixed_rows = [], [], []
    for di, lam in enumerate(shifts):
        tilt = np.exp(lam * t_ns)
        q = tilt / tilt.sum()                  # target distribution on the pool
        w_pool = N * q                         # density ratio relative to the uniform pool
        for ni, n in enumerate(sizes):
            rng = np.random.default_rng([seed, di, ni])
            for r in range(reps):
                idx = rng.choice(N, n, replace=False)
                x, y, w = z[idx], py[idx], w_pool[idx]
                ess_rows.append({"delta": lam, "n": n, "rep": r,
                                 "ess_frac": w.sum() ** 2 / (w ** 2).sum() / n})
                mask = np.ones(N, bool)
                mask[idx] = False                  # exclude training rows from the target risk
                qm = q[mask] / q[mask].sum()
                zt, yt = z[mask], py[mask]
                mse = np.array([np.sum(qm * (yt - ms.predict(ms.fit(x, y, d), zt)) ** 2)
                                for d in range(1, ms.MAX_DEG + 1)])
                o_deg = int(np.argmin(mse)) + 1
                for d in range(1, ms.MAX_DEG + 1):
                    fixed_rows.append({"delta": lam, "n": n, "rep": r, "deg": d,
                                       "oracle_deg": o_deg, "mse": mse[d - 1],
                                       "ratio": mse[d - 1] / mse.min()})
                for c, d in select_degrees(x, y, w, rng).items():
                    rows.append({"delta": lam, "n": n, "rep": r, "criterion": c, "deg": d,
                                 "oracle_deg": o_deg, "hit": int(d == o_deg),
                                 "mse": mse[d - 1], "ratio": mse[d - 1] / mse.min()})
            print(f"    done lambda={lam}, n={n}", flush=True)
    fixed = pd.DataFrame(fixed_rows)
    df = ms.add_bestfix(pd.DataFrame(rows), fixed)
    df["log_ratio"] = np.log(df["ratio"])
    return df, pd.DataFrame(ess_rows), fixed


# ----------------------------------------------------------------------------- diagnostics
def diagnose(px, py, xc, yc, shifts, out, name):
    N = len(px)
    z = (px - px.mean()) / px.std()
    t_ns = normal_scores(px)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    ax = axes[0]
    ax.scatter(px, py, s=5, alpha=0.3)
    grid = np.linspace(px.min(), px.max(), 300)
    zg = (grid - px.mean()) / px.std()
    for d, col in [(1, "tab:green"), (3, "tab:orange"), (6, "tab:red")]:
        coef = ms.fit(z, py, d)
        ax.plot(grid, ms.predict(coef, zg), color=col, lw=2, label=f"degree {d}")
    ax.set_xlabel(xc); ax.set_ylabel(yc)
    ax.set_title(f"{name}: pool fit (N={N})"); ax.legend()
    axes[1].hist(px, bins=40, color="gray", alpha=0.7)
    axes[1].set_title(f"distribution of {xc}"); axes[1].set_xlabel(xc)
    ax = axes[2]
    print("\nEffective sample size of the tilted target (fraction of pool) per lambda:")
    for lam in shifts:
        t = np.exp(lam * t_ns)
        ess = t.sum() ** 2 / (t ** 2).sum() / N
        print(f"  lambda={lam}: {ess:.2f}")
        ax.hist(px, bins=40, weights=t / t.sum(), histtype="step", lw=1.6, label=f"lambda={lam}")
    ax.set_title("target distribution after tilting"); ax.legend(); ax.set_xlabel(xc)
    fig.tight_layout()
    path = os.path.join(out, "diagnostic.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\nSaved {path}. Check: is the relationship visibly curved? is ESS at your largest "
          f"lambda reasonable (>~0.2)?")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="CSV / XLS / XLSX file or whitespace-delimited .dat file")
    ap.add_argument("--uci", type=int, help="UCI dataset id (needs ucimlrepo + internet)")
    ap.add_argument("--x", required=True)
    ap.add_argument("--y", required=True)
    ap.add_argument("--shifts", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--sizes", type=int, nargs="+", default=[20, 40, 80])
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--logx", action="store_true", help="use log(x) (for positive, skewed inputs)")
    ap.add_argument("--max-deg", type=int, default=10, help="largest polynomial degree")
    ap.add_argument("--name", default="real")
    ap.add_argument("--out", default="results_real")
    ap.add_argument("--diagnose", action="store_true", help="only draw diagnostics, no experiment")
    ap.add_argument("--quick", action="store_true", help="smoke test: 20 reps")
    args = ap.parse_args()
    if not args.data and args.uci is None:
        raise SystemExit("Give --data FILE or --uci ID")

    ms.MAX_DEG = args.max_deg
    px, py, xc, yc = load_pool(args)
    out = os.path.join(args.out, args.name)
    os.makedirs(out, exist_ok=True)
    diagnose(px, py, xc, yc, args.shifts, out, args.name)
    if args.diagnose:
        return

    reps = 20 if args.quick else args.reps
    print(f"\nRunning {reps} reps x {len(args.shifts)} shifts x {len(args.sizes)} sizes ...")
    df, ess_raw, fixed = run(px, py, args.shifts, args.sizes, reps, args.seed)

    order = REAL_CRITERIA + ["BESTFIX"]
    summary = ms.summarize(df, order)
    ci = ms.median_cis(df, args.seed)
    paired = ms.paired_comparisons(df, args.seed, PAIRS_REAL)
    ess = ess_raw.groupby(["delta", "n"])["ess_frac"].mean().round(3).reset_index()

    df.to_csv(f"{out}/raw.csv", index=False)
    summary.to_csv(f"{out}/summary.csv", index=False)
    ci.to_csv(f"{out}/median_ci.csv", index=False)
    paired.to_csv(f"{out}/paired_vs_baselines.csv", index=False)
    ess.to_csv(f"{out}/ess.csv", index=False)
    ms.fixed_degree_table(fixed).to_csv(f"{out}/fixed_degree_table.csv", index=False)
    ms.fig_regret(ci, f"{out}/fig_regret_vs_shift.png",
                  f"{args.name}: selected-model target MSE / best candidate (1 = optimal)",
                  criteria=MAIN_REAL, sizes=args.sizes, xlabel="tilt strength (lambda)")
    ms.fig_ess(ess, f"{out}/fig_ess.png", sizes=args.sizes, xlabel="tilt strength (lambda)")

    pd.set_option("display.width", 170)
    print("\nKish effective sample size of training weights (fraction of n):")
    print(ess.pivot(index="delta", columns="n", values="ess_frac"))
    print("\nMedian regret ratio (BESTFIX = best fixed degree in hindsight):")
    print(summary.pivot_table(index=["delta", "n"], columns="criterion", values="median_ratio",
                              observed=True)[MAIN_REAL].round(2))
    sig = paired[paired.ci_excludes_1].round(3)
    print("\nPaired comparisons with 95% CI excluding 1 (factor < 1 => A has lower regret):")
    print(sig.to_string(index=False) if len(sig) else "  none")
    print(f"\nFiles written to ./{out}/")


if __name__ == "__main__":
    main()
