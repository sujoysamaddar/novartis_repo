# Novartis – Breast Cancer Progression Prediction (Kaggle)

Day-99 landmark risk ranking for advanced breast cancer: rank patients by risk of earlier progression using only data up to Day 99. Metric: Harrell's C-index computed separately for trial and registry patients and averaged.

**The competition data is not in this repository** (the competition rules forbid redistribution). Get it from the [competition page](https://www.kaggle.com/competitions/novartis-breastcancer) after accepting the rules.

## Contents
| Path | What it is |
|---|---|
| `notebooks/novartis_final.ipynb` | **Final solution (v3)** and research analysis. Four-model rank ensemble (ridge Cox, boosted Cox stumps, Extra-Trees on martingale residuals, AFT boosting). Switch `VARIANT` = `full` or `hedge`. Writes `submission.csv`. Needs pandas, numpy, scipy, scikit-learn, xgboost, matplotlib, statsmodels. |
| `notebooks/novartis_complete_v2.ipynb`, `solution_v1.py` | Earlier versions, kept for comparison. |
| `research/` | Experiment harness and scripts behind the reported numbers (`lib.py`, `members2.py`, `prior2.py`, `exp*.py`, figure scripts). Scripts expect the data in `/home/user/novartis/data`; edit the path at the top of `lib.py`. |
| `docs/RESEARCH_REPORT.md` | Methods, results and 17 critical checks. |
| `docs/STUDY_PUBLIC_NOTEBOOKS.md` | Study of the 21 public competition notebooks and what it implies. |
| `figures/` | Result figures (aggregates only). |

## Results (registry cross-validation; trial patients are not in the training data)
- `full` variant: CV C-index about 0.647; `hedge` variant (no prior-therapy features) about 0.635; previous model 0.630.
- Main improvements in v3: prior-therapy timing features (about +0.006), study-dependent count features removed (shift robustness), `THERAPY5` mapped to premenopausal.
- Trial-patient performance cannot be validated from the training data.

## Running on Kaggle
Import the notebook, attach the competition data, turn Internet off, set `VARIANT`, Save & Run All. `RUN_RESEARCH` / `RUN_CRITICAL` switch off the extra analyses; the submission is written before they run.

Notebook text and ideas adapted from public notebooks are credited in `docs/STUDY_PUBLIC_NOTEBOOKS.md`.

## License
Code and documents in this repository are released under the [Apache License 2.0](LICENSE). The competition data is not included and remains subject to the competition rules.
