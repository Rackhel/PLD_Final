#!/usr/bin/env python3
"""Figures and summary numbers for the final report.

Reads the saved result CSVs (results_v4/, results_real/) and writes PNG figures to
final_report/figures/. Run from the project folder:
    python final_report/make_figures.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "final_report", "figures")
os.makedirs(OUT, exist_ok=True)

SETS = {
    "Base": "results_v4/base", "Cubic": "results_v4/cubic", "Noisy": "results_v4/noisy",
    "Quintic": "results_v4/quintic", "Abalone": "results_real/abalone_shell",
    "Airfoil": "results_real/airfoil_frequency", "Power Plant": "results_real/powerplant_AT",
}
# categorical slots 1-3 of the reference palette, plus a neutral reference
COL = {"VC": "#257de0", "CV": "#f47230", "IWCV": "#00b894", "BESTFIX": "#6b6b6b"}
MRK = {"VC": "o", "CV": "s", "IWCV": "^", "BESTFIX": "D"}
LS = {"VC": "-", "CV": "--", "IWCV": ":", "BESTFIX": "-."}
TXT, TXT2, GRID = "#191919", "#666666", "#e3e3e3"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": "#9a9a9a",
    "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2, "text.color": TXT,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def load(kind):
    frames = []
    for name, p in SETS.items():
        d = pd.read_csv(os.path.join(ROOT, p, f"{kind}.csv"))
        d.insert(0, "set", name)
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


S, P = load("summary"), load("paired_vs_baselines")
RAW = {n: pd.read_csv(os.path.join(ROOT, p, "raw.csv")) for n, p in SETS.items()}


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6, which="major")
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- Fig 1: synthetic design
def fig_design():
    x = np.linspace(-3, 4, 500)
    fs = {"Base / Noisy": lambda x: np.sin(1.5 * x) + 0.3 * x,
          "Cubic": lambda x: 0.3 * x ** 3 - 0.5 * x,
          "Quintic": lambda x: 0.05 * x ** 5 - 0.3 * x ** 3 + 0.5 * x}
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.3, 3.0), sharex=True,
                               gridspec_kw={"height_ratios": [2.2, 1]})
    cols = ["#257de0", "#f47230", "#00b894"]
    lss = ["-", "--", ":"]
    for (lab, f), c, ls in zip(fs.items(), cols, lss):
        a.plot(x, f(x), color=c, ls=ls, lw=1.6, label=lab)
    a.set_ylim(-4, 6)
    a.set_ylabel("f(x)")
    a.legend(frameon=False, loc="upper left")
    grid(a)
    a.set_title("(a) Synthetic regression functions", loc="left")
    pdf = lambda x, m: np.exp(-0.5 * (x - m) ** 2) / np.sqrt(2 * np.pi)
    b.fill_between(x, pdf(x, 0), color="#9a9a9a", alpha=0.35, lw=0)
    b.plot(x, pdf(x, 0), color="#6b6b6b", lw=1.2)
    for m, ls in [(0.5, "--"), (1.0, "-")]:
        b.plot(x, pdf(x, m), color=TXT, ls=ls, lw=1.1)
    b.text(-2.4, 0.30, "train  N(0,1)", color="#6b6b6b", fontsize=7)
    b.text(1.9, 0.30, "target N(δ,1)\nδ = 0.5, 1.0", color=TXT, fontsize=7)
    b.set_ylim(0, 0.45)
    b.set_ylabel("density")
    b.set_xlabel("x")
    b.set_title("(b) Training and target input distributions", loc="left")
    grid(b)
    fig.tight_layout(h_pad=0.6)
    fig.savefig(os.path.join(OUT, "fig1_design.png"))
    plt.close(fig)


# ---------------------------------------------------------------- Fig 2: regret vs shift
def fig_regret():
    names = list(SETS)
    fig, axes = plt.subplots(3, 7, figsize=(7.0, 4.1), sharex=True)
    for j, name in enumerate(names):
        for i, n in enumerate([20, 40, 80]):
            ax = axes[i, j]
            sub = S[(S.set == name) & (S.n == n)]
            for c in ["BESTFIX", "VC", "CV", "IWCV"]:
                s = sub[sub.criterion == c].sort_values("delta")
                ax.plot(s.delta, s.median_ratio, color=COL[c], ls=LS[c], marker=MRK[c], ms=3.2,
                        mec="white", mew=0.5, lw=1.2, label=c)
            ax.set_yscale("log")
            lo = sub[sub.criterion.isin(["VC", "CV", "IWCV", "BESTFIX"])].median_ratio
            ax.set_ylim(0.95, max(1.12, lo.max() * 1.15))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: ""))
            ax.set_yticks(ticks_for(lo.max()))
            ax.set_xticks([0, 0.5, 1.0])
            ax.set_xticklabels(["0", ".5", "1"])
            grid(ax)
            if i == 0:
                ax.set_title(name, fontsize=8, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"n = {n}\nmedian regret", fontsize=7.5)
            if i == 2:
                ax.set_xlabel("shift" if j < 4 else "tilt λ", fontsize=7)
    h, l = axes[0, 0].get_legend_handles_labels()
    order = [1, 2, 3, 0]
    fig.legend([h[k] for k in order], ["VC", "CV", "IWCV", "BESTFIX (hindsight)"], ncol=4,
               frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(w_pad=0.25, h_pad=0.5, rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(OUT, "fig2_regret_vs_shift.png"))
    plt.close(fig)


def ticks_for(mx):
    if mx < 1.12:
        return [1, 1.05, 1.1]
    if mx < 1.4:
        return [1, 1.1, 1.2, 1.3]
    if mx < 2.2:
        return [1, 1.5, 2]
    if mx < 3.5:
        return [1, 2, 3]
    return [1, 2, 4]


# ---------------------------------------------------------------- Fig 3: paired outcome counts
def paired_counts():
    P["res"] = np.where(P.ci_excludes_1, np.where(P.factor_A_over_B < 1, "better", "worse"), "tie")
    rows = []
    for a, b in [("IWCV", "CV"), ("VC", "CV"), ("VC", "IWCV")]:
        sub = P[(P.A == a) & (P.B == b)]
        for lab, s in [("no shift (21)", sub[sub.delta == 0]), ("shifted (42)", sub[sub.delta > 0])]:
            vc = s.res.value_counts()
            rows.append(dict(cmp=f"{a} vs {b}", part=lab, better=vc.get("better", 0),
                             tie=vc.get("tie", 0), worse=vc.get("worse", 0)))
    return pd.DataFrame(rows)


def fig_paired(pc):
    fig, ax = plt.subplots(figsize=(3.3, 2.05))
    cmap = {"better": "#257de0", "tie": "#cfcfcf", "worse": "#f47230"}
    ylabels, y = [], 0
    ys = []
    for _, r in pc.iterrows():
        left = 0
        tot = r.better + r.tie + r.worse
        for k in ["better", "tie", "worse"]:
            v = r[k] / tot
            ax.barh(y, v, left=left, color=cmap[k], height=0.72, edgecolor="white", lw=1.2,
                    label=k if y == 0 else None)
            if r[k] > 0:
                ax.text(left + v / 2, y, str(int(r[k])), ha="center", va="center", fontsize=7,
                        color="white" if k != "tie" else TXT)
            left += v
        ylabels.append(f"{r.cmp}, {r.part}")
        ys.append(y)
        y += 1 if r.part.startswith("no") else 1.45
    ax.set_yticks(ys)
    ax.set_yticklabels(ylabels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("share of conditions (paired 95% bootstrap interval)")
    ax.legend(["first criterion better", "inconclusive", "first criterion worse"], ncol=3,
              frameon=False, loc="lower center", bbox_to_anchor=(0.35, 1.0), fontsize=6.8,
              handlelength=1.2, columnspacing=0.8)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_paired.png"))
    plt.close(fig)


# ---------------------------------------------------------------- Fig 4: degree distributions
def fig_degrees():
    panels = [("Cubic", 80), ("Quintic", 80), ("Abalone", 80), ("Power Plant", 80)]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.85), sharey=True)
    degs = np.arange(1, 11)
    w = 0.27
    for ax, (name, n) in zip(axes, panels):
        raw = RAW[name]
        sub = raw[(raw.delta == 1.0) & (raw.n == n)]
        orc = sub[sub.criterion == "CV"].oracle_deg.value_counts(normalize=True).reindex(degs, fill_value=0)
        ax.bar(degs, orc.values, width=0.92, color="#ececec", edgecolor="#b5b5b5", lw=0.6,
               label="per-repetition best degree")
        for k, c in enumerate(["VC", "CV", "IWCV"]):
            fr = sub[sub.criterion == c].deg.value_counts(normalize=True).reindex(degs, fill_value=0)
            ax.bar(degs + (k - 1) * w, fr.values, width=w * 0.92, color=COL[c], label=c)
        ax.set_title(f"{name} (n = {n})", fontsize=8, fontweight="bold")
        ax.set_xticks(degs)
        ax.set_xlabel("selected degree")
        grid(ax)
    axes[0].set_ylabel("share of repetitions")
    axes[0].set_ylim(0, 1)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout(w_pad=0.6)
    fig.savefig(os.path.join(OUT, "fig4_degrees.png"))
    plt.close(fig)


# ---------------------------------------------------------------- Fig 5: tail regret IWCV vs CV
def fig_tail():
    t = S[S.criterion.isin(["CV", "IWCV", "VC"])].pivot_table(
        index=["set", "delta", "n"], columns="criterion", values="p90_ratio").reset_index()
    fig, ax = plt.subplots(figsize=(3.3, 2.55))
    for d, m, c, lab in [(0.5, "o", "#8fb9ee", "shift 0.5"), (1.0, "^", "#1a5fb4", "shift 1.0")]:
        s = t[t.delta == d]
        ax.scatter(s.CV, s.IWCV, marker=m, s=22, color=c, edgecolor="white", lw=0.5, label=lab,
                   zorder=3)
    lim = (1, 1e4)
    ax.plot(lim, lim, color="#9a9a9a", lw=0.9, ls="--", zorder=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.text(1.4, 2500, "IWCV tail heavier", fontsize=7, color=TXT2)
    ax.text(600, 1.6, "CV tail heavier", fontsize=7, color=TXT2, ha="center")
    ax.set_xlabel("CV: 90th-percentile regret")
    ax.set_ylabel("IWCV: 90th-percentile regret")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.1))
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_tail.png"))
    plt.close(fig)
    sh = t[t.delta > 0]
    return dict(n=len(sh), iw_higher=int((sh.IWCV > sh.CV * 1.0001).sum()),
                equal=int((np.isclose(sh.IWCV, sh.CV)).sum()),
                median_ratio=float(np.median(sh.IWCV / sh.CV)),
                vc_lower_than_cv=int((sh.VC < sh.CV).sum()))


# ---------------------------------------------------------------- Fig 6: ESS and VC penalty
def fig_mech():
    ess = load("ess")
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 1.85))
    for d, c, m in [(0.0, "#bdbdbd", "o"), (0.5, "#8fb9ee", "s"), (1.0, "#1a5fb4", "^")]:
        s = ess[ess.delta == d].groupby("n").ess_frac.agg(["min", "max", "median"])
        a.plot(s.index, s["median"], color=c, marker=m, ms=4, lw=1.3, label=f"shift {d:g}")
        a.fill_between(s.index, s["min"], s["max"], color=c, alpha=0.25, lw=0)
    a.set_xscale("log", base=2)
    a.set_xticks([20, 40, 80]); a.set_xticklabels(["20", "40", "80"])
    a.set_ylim(0, 1.05)
    a.set_xlabel("training size n")
    a.set_ylabel("Kish ESS / n")
    a.set_title("(a) Weight concentration", loc="left")
    a.legend(frameon=False, fontsize=6.5, loc="lower left")
    grid(a)
    degs = np.arange(1, 11)
    for n, c, ls in [(20, "#1a5fb4", "-"), (40, "#5b95dc", "--"), (80, "#9cc1ef", ":")]:
        vals = []
        for d in degs:
            p = (d + 1) / n
            vals.append(1 / (1 - np.sqrt(p - p * np.log(p) + np.log(n) / (2 * n))))
        b.plot(degs, vals, color=c, ls=ls, lw=1.5, label=f"n = {n}")
        b.text(10.3, vals[-1], f"n={n}", fontsize=6.5, va="center", color=TXT2)
    b.set_yscale("log")
    b.set_yticks([1, 2, 5, 10, 20, 40])
    b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    b.set_xlim(1, 12.2)
    b.set_xticks([1, 4, 7, 10])
    b.set_xlabel("degree d")
    b.set_ylabel("VC penalty factor")
    b.set_title("(b) VC penalty", loc="left")
    grid(b)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(OUT, "fig6_mechanisms.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_design()
    fig_regret()
    pc = paired_counts()
    print(pc.to_string(index=False))
    fig_paired(pc)
    fig_degrees()
    print("tail:", fig_tail())
    fig_mech()
    print("figures written to", OUT)
