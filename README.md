# Novartis – Breast Cancer Progression Prediction (Kaggle)

Day-99 landmark risk ranking for advanced breast cancer: rank patients by risk of earlier progression using only data up to Day 99. Metric: Harrell's C-index computed separately for trial and registry patients and averaged.

**The competition data is not in this repository** (the competition rules forbid redistribution). Get it from the [competition page](https://www.kaggle.com/competitions/novartis-breastcancer) after accepting the rules.

## Contents
| Path | What it is |
|---|---|
| `notebooks/novartis_FINAL.ipynb` | **Final notebook (v14), the one to run on Kaggle.** Same as v13 plus tuned hyper-parameters (`TUNED = True`; `False` restores the earlier settings), a gated trial-weighted training option (used only if it passes a cross-validated gain rule on the full test file), a quick-start box, and `MODE = "backup"` by default (about 6 minutes; `"full"` also runs the research sections). Registry cross-validation 0.6484 on the reporting seeds (literature prior weight 0.20). In `MODE = "full"` it also runs research analyses 6.18 to 6.25 (ensemble anatomy, prediction stability, error analysis, incremental value, detectability, cut-off scans, interaction map, hazard over time). The TabPFN v2 regressor and classifier were tested with real weights (`research/exp30.py`) and add only +0.0006 to +0.0008 to the blend, below the gain gate. |
| `notebooks/novartis_v13.ipynb` | **Latest notebook (v13).** Rank ensemble of eight survival learners with a literature prior and study-specific blend weights, time-stratified cross-validation, and added audits (subgroups, prior, calibration, permutation test, leaderboard noise). One switch, `MODE` = `fast` / `backup` / `full`, controls the run (`fast` writes and checks `submission.csv` in a few minutes). Ends with a check that `/kaggle/working/submission.csv` exists and is valid. Optional pretrained members (SurvivalPFN, TabPFN) are used only if their files are attached and they pass a cross-validation gain rule. |
| `notebooks/novartis_final.ipynb` | **Final solution (v3)** and research analysis. Four-model rank ensemble (ridge Cox, boosted Cox stumps, Extra-Trees on martingale residuals, AFT boosting). Switch `VARIANT` = `full` or `hedge`. Writes `submission.csv`. Needs pandas, numpy, scipy, scikit-learn, xgboost, matplotlib, statsmodels. |
| `notebooks/novartis_complete_v2.ipynb`, `solution_v1.py` | Earlier versions, kept for comparison. |
| `research/` | Experiment harness and scripts behind the reported numbers (`lib.py`, `members2.py`, `prior2.py`, `exp*.py`, figure scripts). Scripts expect the data in `/home/user/novartis/data`; edit the path at the top of `lib.py`. |
| `docs/RESEARCH_REPORT.md` | Methods, results and 17 critical checks. |
| `docs/STUDY_PUBLIC_NOTEBOOKS.md` | Study of the 21 public competition notebooks and what it implies. |
| `figures/` | Result figures (aggregates only). |

## Results (registry cross-validation; trial patients are not in the training data)
- Latest (final): registry C-index 0.6484 on the reporting seeds. This is +0.005 over v13's 0.6436, from tuned hyper-parameters (+0.003) and a higher weight on the literature prior (+0.002). Neither gain is distinguishable from zero at the patient level: resampling patients moves the C-index six times more than changing fold seeds, and the smallest paired difference the data can detect is about 0.005. v13: 0.644 (3 x 5-fold, time-stratified folds, seeds never used for a model choice). New features, stacking, extra model types, bagging, imputation and pseudo-value members were tested under a pre-set adoption rule and none was adopted.
- Older results below were measured with earlier folds and are about 0.003 optimistic.
- `full` variant: CV C-index about 0.647; `hedge` variant (no prior-therapy features) about 0.635; previous model 0.630.
- Main improvements in v3: prior-therapy timing features (about +0.006), study-dependent count features removed (shift robustness), `THERAPY5` mapped to premenopausal.
- Trial-patient performance cannot be validated from the training data.

## Running on Kaggle
Create the notebook from the competition's Code tab (this attaches the data), import `notebooks/novartis_v13.ipynb`, turn Internet off, set `MODE` (`fast` for a quick submission) and `VARIANT` (`full` main entry, `hedge` backup), then Save & Run All. The last cell prints `FINAL CHECK PASSED` with the number of test patients; submit `submission.csv` from the Output tab.

Older notebooks: import the notebook, attach the competition data, turn Internet off, set `VARIANT`, Save & Run All. `RUN_RESEARCH` / `RUN_CRITICAL` switch off the extra analyses; the submission is written before they run.

Notebook text and ideas adapted from public notebooks are credited in `docs/STUDY_PUBLIC_NOTEBOOKS.md`.
