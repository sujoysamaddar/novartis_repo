# Novartis – Breast Cancer Progression Prediction (Kaggle)

Day-99 landmark risk ranking for advanced breast cancer: rank patients by risk of earlier progression using only data up to Day 99. Metric: Harrell's C-index computed separately for trial and registry patients and averaged.

**The competition data is not in this repository** (the competition rules forbid redistribution). Get it from the [competition page](https://www.kaggle.com/competitions/novartis-breastcancer) after accepting the rules.

## Contents
| Path | What it is |
|---|---|
| `notebooks/novartis_FINAL.ipynb` | **Final notebook, the one to run on Kaggle.** A `PRESET` switch chooses the model: `"best_public"` (default) is the model that scored 0.69 on the public leaderboard (the v6 model; local cross-validation 0.6436); `"latest"` uses tuned hyper-parameters, a literature-prior weight of 0.20, an average with a model without prior-therapy features and gated trial-weighted training (local cross-validation 0.649). `MODE` = `fast` / `backup` / `full` controls how much runs (default `backup`; `full` adds the research analyses). It ends with a check that `/kaggle/working/submission.csv` exists and is valid. |
| `notebooks/novartis_v13.ipynb` | **Latest notebook (v13).** Rank ensemble of eight survival learners with a literature prior and study-specific blend weights, time-stratified cross-validation, and added audits (subgroups, prior, calibration, permutation test, leaderboard noise). One switch, `MODE` = `fast` / `backup` / `full`, controls the run (`fast` writes and checks `submission.csv` in a few minutes). Ends with a check that `/kaggle/working/submission.csv` exists and is valid. Optional pretrained members (SurvivalPFN, TabPFN) are used only if their files are attached and they pass a cross-validation gain rule. |
| `notebooks/novartis_final.ipynb` | **Final solution (v3)** and research analysis. Four-model rank ensemble (ridge Cox, boosted Cox stumps, Extra-Trees on martingale residuals, AFT boosting). Switch `VARIANT` = `full` or `hedge`. Writes `submission.csv`. Needs pandas, numpy, scipy, scikit-learn, xgboost, matplotlib, statsmodels. |
| `notebooks/novartis_complete_v2.ipynb`, `solution_v1.py` | Earlier versions, kept for comparison. |
| `research/` | Experiment harness and scripts behind the reported numbers (`lib.py`, `members2.py`, `prior2.py`, `exp*.py`, figure scripts). Scripts expect the data in `/home/user/novartis/data`; edit the path at the top of `lib.py`. |
| `docs/RESEARCH_REPORT.md` | Methods, results and 17 critical checks. |
| `docs/STUDY_PUBLIC_NOTEBOOKS.md` | Study of the 21 public competition notebooks and what it implies. |
| `figures/` | Result figures (aggregates only). |

## Results (registry cross-validation; trial patients are not in the training data)
- Final notebook: the default preset (`best_public`) has registry C-index 0.6436 on the reporting seeds and scored 0.69 publicly. The `latest` preset scores higher locally (0.649) but the gain is not distinguishable from zero at the patient level (the smallest paired difference the data can detect is about 0.005), and it has not been shown to help on the leaderboard.
- Older results below were measured with earlier folds and are about 0.003 optimistic.
- `full` variant: CV C-index about 0.647; `hedge` variant (no prior-therapy features) about 0.635; previous model 0.630.
- Main improvements in v3: prior-therapy timing features (about +0.006), study-dependent count features removed (shift robustness), `THERAPY5` mapped to premenopausal.
- Trial-patient performance cannot be validated from the training data.

## Running on Kaggle
Create the notebook from the competition's Code tab (this attaches the data), import `notebooks/novartis_v13.ipynb`, turn Internet off, set `MODE` (`fast` for a quick submission) and `VARIANT` (`full` main entry, `hedge` backup), then Save & Run All. The last cell prints `FINAL CHECK PASSED` with the number of test patients; submit `submission.csv` from the Output tab.

Older notebooks: import the notebook, attach the competition data, turn Internet off, set `VARIANT`, Save & Run All. `RUN_RESEARCH` / `RUN_CRITICAL` switch off the extra analyses; the submission is written before they run.

Notebook text and ideas adapted from public notebooks are credited in `docs/STUDY_PUBLIC_NOTEBOOKS.md`.
