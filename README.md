# Which Model-Selection Criterion Survives Covariate Shift?

Course project for *Predictive Learning from Data* (NTNU, Fall 2026).
Rackhel Fernando, Chen, Yung Yan, Chen, Guan Jun.

We compare AIC/BIC variants, the practical VC bound, 5-fold cross-validation (CV) and
importance-weighted CV (IWCV) for choosing polynomial degree from 20–80 training points
when the input distribution shifts between training and deployment. The study covers
four synthetic settings and three single-predictor UCI case studies (Abalone, Airfoil,
Combined Cycle Power Plant), 63 conditions × 300 repetitions.

- **Final report:** [`final_report/Final_Report_Model_Selection_Under_Covariate_Shift.pdf`](final_report/Final_Report_Model_Selection_Under_Covariate_Shift.pdf)
- **Detailed results and notes:** [`RESULTS_AND_FINDINGS.md`](RESULTS_AND_FINDINGS.md)

## Repository layout

| Path | Contents |
|---|---|
| `model_selection_experiment_v4.py` | Final synthetic experiment (Base, Cubic, Noisy, Quintic) |
| `real_data_experiment.py` | Real-data runner (tilted-pool shift); imports the v4 script |
| `pilot_model_selection.py`, `model_selection_experiment.py`, `model_selection_experiment_v3.py` | Earlier versions, kept for history |
| `results_v4/`, `results_real/` | Saved outputs used in the report (CSV + figures) |
| `results/` | Outputs of the earlier v2/v3 runs |
| `data/` | UCI datasets (Abalone, Airfoil, Power Plant, Concrete) and their readme files |
| `final_report/` | Report (.docx/.pdf), `make_figures.py`, `build_report.py`, figures |
| `presentation/` | Midterm and final slides, slide outline, presenter notes |
| `archive/` | Earlier report draft |
| `PL_literature_review.pdf` | Literature review |

## Reproducing the results

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; use `source .venv/bin/activate` elsewhere
pip install -r requirements.txt

# synthetic study
python model_selection_experiment_v4.py --scenario all --reps 300 --out results_v4

# real-data case studies
python real_data_experiment.py --uci 1 --x shell --y rings --reps 300 --name abalone_shell
python real_data_experiment.py --data data/airfoil_self_noise.dat --x frequency --y sound_pressure_level --reps 300 --seed 0 --name airfoil_frequency --out results_real
python real_data_experiment.py --data data/Folds5x2_pp.xlsx --x AT --y PE --reps 300 --seed 0 --name powerplant_AT --out results_real

# figures and report (.docx); export to PDF from Word
python final_report/make_figures.py
python final_report/build_report.py
```

All runs use seed 0. The Abalone run downloads the data from the UCI repository
(needs internet); a local copy is also in `data/`.

## Data sources

- Abalone — Nash et al., UCI Machine Learning Repository, 1994.
- Airfoil Self-Noise — Brooks, Pope & Marcolini, UCI Machine Learning Repository, 1989.
- Combined Cycle Power Plant — Tüfekci & Kaya, UCI Machine Learning Repository, 2014.
- Concrete Compressive Strength — Yeh, UCI Machine Learning Repository (examined and rejected; see `RESULTS_AND_FINDINGS.md`).
