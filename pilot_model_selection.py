"""
Pilot: which model-selection criterion survives covariate shift?
Synthetic, univariate polynomial regression (degrees 1..MAX_DEG).

Setup
  y = f(x) + noise,  f(x) = sin(1.5 x) + 0.3 x   (not a polynomial -> misspecified)
  train x ~ N(0, 1);  test x ~ N(delta, 1)        (delta = shift strength)
  importance weight w(x) = N(x; delta, 1) / N(x; 0, 1)   (known by construction)

Criteria (select a degree using the training sample only)
  AIC, BIC, VC penalization (Cherkassky form, h = degree + 1), 5-fold CV, 5-fold IWCV

Evaluation (per repetition)
  - fit every candidate degree on the training sample
  - oracle = candidate with lowest MSE on a large shifted test sample
  - report: MSE of selected model, ratio to oracle MSE, hit rate (selected == oracle)
  - report Kish effective sample size of the weights at each shift level

Run:  python pilot_model_selection.py [reps]
"""
import sys
import numpy as np
import pandas as pd
from numpy.polynomial import legendre as L

MAX_DEG = 10
SIGMA_NOISE = 0.3
N_TEST = 5000
SIZES = [20, 40, 80]
SHIFTS = [0.0, 0.5, 1.0]          # test mean shift (train mean = 0, both sd = 1)
N_FOLDS = 5
CRITERIA = ["AIC", "BIC", "VC", "CV", "IWCV"]


def f_true(x):
    return np.sin(1.5 * x) + 0.3 * x


def weight(x, delta):
    # N(x; delta,1) / N(x; 0,1)
    return np.exp(delta * x - 0.5 * delta ** 2)


def design(x, deg):
    # Legendre basis on x/4 for numerical stability (same function space as monomials)
    return L.legvander(x / 4.0, deg)


def fit(x, y, deg):
    A = design(x, deg)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def predict(coef, x):
    return design(x, len(coef) - 1) @ coef


def vc_penalized(rss, n, h):
    """Cherkassky-style VC penalization: R_emp / (1 - sqrt(p - p ln p + ln n / (2n)))_+ , p = h/n."""
    p = h / n
    denom = 1.0 - np.sqrt(p - p * np.log(p) + np.log(n) / (2.0 * n))
    if denom <= 0:
        return np.inf
    return (rss / n) / denom


def kfold_scores(x, y, w, deg, rng):
    n = len(x)
    idx = rng.permutation(n)
    folds = np.array_split(idx, N_FOLDS)
    cv, iwcv = 0.0, 0.0
    for val in folds:
        tr = np.setdiff1d(idx, val)
        coef = fit(x[tr], y[tr], deg)
        loss = (y[val] - predict(coef, x[val])) ** 2
        cv += loss.sum()
        iwcv += (w[val] * loss).sum()
    return cv / n, iwcv / n


def select_degrees(x, y, w, rng):
    """Return dict criterion -> chosen degree, using training data only."""
    n = len(x)
    scores = {c: [] for c in CRITERIA}
    for deg in range(1, MAX_DEG + 1):
        k = deg + 1
        coef = fit(x, y, deg)
        rss = float(np.sum((y - predict(coef, x)) ** 2))
        rss = max(rss, 1e-12)
        scores["AIC"].append(n * np.log(rss / n) + 2 * k)
        scores["BIC"].append(n * np.log(rss / n) + k * np.log(n))
        scores["VC"].append(vc_penalized(rss, n, k))
        cv, iwcv = kfold_scores(x, y, w, deg, rng)
        scores["CV"].append(cv)
        scores["IWCV"].append(iwcv)
    return {c: int(np.argmin(s)) + 1 for c, s in scores.items()}


def main(reps=100, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    ess_rows = []
    for delta in SHIFTS:
        # one large shifted test set per shift level
        x_te = rng.normal(delta, 1.0, N_TEST)
        y_te = f_true(x_te) + rng.normal(0, SIGMA_NOISE, N_TEST)
        for n in SIZES:
            for r in range(reps):
                x = rng.normal(0.0, 1.0, n)
                y = f_true(x) + rng.normal(0, SIGMA_NOISE, n)
                w = weight(x, delta)
                ess_rows.append({"delta": delta, "n": n, "ess_frac": w.sum() ** 2 / (w ** 2).sum() / n})

                # test MSE of every candidate (on shifted test set)
                te_mse = np.array([
                    np.mean((y_te - predict(fit(x, y, d), x_te)) ** 2)
                    for d in range(1, MAX_DEG + 1)
                ])
                oracle_deg = int(np.argmin(te_mse)) + 1
                oracle_mse = te_mse.min()

                chosen = select_degrees(x, y, w, rng)
                for c, d in chosen.items():
                    rows.append({
                        "delta": delta, "n": n, "criterion": c, "rep": r,
                        "deg": d, "mse": te_mse[d - 1],
                        "ratio": te_mse[d - 1] / oracle_mse,
                        "hit": int(d == oracle_deg),
                        "oracle_deg": oracle_deg,
                    })

    df = pd.DataFrame(rows)
    ess = pd.DataFrame(ess_rows).groupby(["delta", "n"])["ess_frac"].mean().round(2)

    summary = (df.groupby(["delta", "n", "criterion"])
                 .agg(mean_mse=("mse", "mean"),
                      median_ratio=("ratio", "median"),
                      mean_ratio=("ratio", "mean"),
                      hit_rate=("hit", "mean"),
                      mean_deg=("deg", "mean"))
                 .round(3).reset_index())
    summary["criterion"] = pd.Categorical(summary["criterion"], CRITERIA, ordered=True)
    summary = summary.sort_values(["delta", "n", "criterion"])

    df.to_csv("pilot_raw.csv", index=False)
    summary.to_csv("pilot_summary.csv", index=False)
    pd.set_option("display.width", 140)
    print("Kish effective sample size (fraction of n) of importance weights:")
    print(ess.unstack("n"))
    print("\nMean oracle degree by (delta, n):")
    print(df[df.criterion == "CV"].groupby(["delta", "n"])["oracle_deg"].mean().round(2).unstack("n"))
    print("\nSummary (ratio = selected test MSE / oracle test MSE):")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    main(reps)
