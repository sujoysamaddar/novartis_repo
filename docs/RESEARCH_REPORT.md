# Early prediction of progression-free survival in advanced breast cancer: a Day-99 landmark analysis

*Novartis – Breast Cancer Progression Prediction (Kaggle). Analysis of the 1,146-patient training set (observational registry, STUDYTYPE 2). Figures: `research/figures/`. Code: `research/`. Final models: `novartis_solution_v2.ipynb`.*

## Abstract
**Objective.** Rank patients on the Day-99 landmark risk set by risk of earlier progression, using only data up to Day 99, and identify what drives the ranking.
**Methods.** 1,146 registry patients (606 progression events, 47% censored). Engineered patient-level features from eight longitudinal and prior-therapy tables. Compared survival model families under repeated, paired, stratified 5-fold cross-validation (CV), checked feature-group selection with nested CV, tested the difference to the previous model with a paired bootstrap, and characterised the final model by Uno's C, time-dependent AUC, risk-group Kaplan–Meier curves, multivariable Cox regression with proportional-hazards (PH) checks, SHAP, grouped permutation importance and a pseudo-domain shift test.
**Results.** The final four-model ensemble reaches a CV C-index of 0.639–0.643 (previous model 0.628; paired Δ = +0.012, 95% CI −0.002 to +0.025, one-sided p = 0.04; better in 4/4 CV repeats). The top vs bottom out-of-fold risk quintile has a hazard ratio of 3.56 (2.72–4.67); 2-year progression-free survival falls from 82% to 41% across quintiles. Baseline characteristics and prior-therapy history carry most of the signal; Day-99 vitals, ECG and quality-of-life summaries do not help and slightly hurt.
**Main limitation.** Training contains no trial patients, but half of the competition score is computed on trial patients. Transport to that population cannot be tested with the supplied data.

## 1. Data and design
- Landmark design: every patient has PROGRESSDAY > 99 and all features are measured on or before Day 99. No feature day exceeds 99 (checked in all eight tables), and prior-therapy end days are ≤ 78. No leakage found. All entries occur at Day 99 < the smallest event time (100), so the Cox risk sets need no left-truncation correction.
- Outcome: 606 progressions, 540 censored (median censored follow-up ≈ 1,400 days; median event time ≈ 550 days).
- Only about 4 events per candidate feature in the full 151-feature set, so overfitting is the central modelling risk.
- Metric: stratified Harrell C. Only registry patients are available for development.

## 2. Methods
**Features.** Patient-level baseline fields; summaries (first, last, min, max, mean, change, count) of each longitudinal table; prior-therapy counts, timing and response. Columns constant in training (study-specific aliases) and the sparse high-dimensional adverse-event, history and concomitant-medication count blocks were removed.
**Models** (all produce a risk score, ranked to percentiles before averaging): L2-penalised Cox (own L-BFGS implementation, Breslow ties); boosted Cox stumps (XGBoost, depth 1); Extra-Trees regression on Cox null-model martingale residuals; AFT boosting (normal). Final model = rank average of the four.
**Evaluation.** Repeated stratified 5-fold CV with identical splits across candidates so that comparisons are paired. Feature-group choice evaluated by nested CV (inner 4-fold picks among all 63 group subsets). Difference to the previous model: patient-level paired bootstrap (400 resamples) on out-of-fold predictions. Discrimination: Harrell C, Uno's IPCW C at several horizons, cumulative/dynamic AUC. Inference: Breslow Cox regression (statsmodels), robust to near-constant covariates by exclusion; PH check by regressing scaled Schoenfeld residuals on rank time, supplemented by hazard ratios estimated separately in 100–400, 400–900 and >900 day windows.

## 3. Results
### 3.1 Model development (Figure r1)
| Variant | CV C-index (mean ± SD of repeats) |
|---|---|
| Previous model (stumps + ridge, 151 features) | 0.628 ± 0.004 |
| + 19 engineered clinical features | 0.621 ± 0.005 (no gain) |
| Extra-Trees, 58 core features | 0.631 ± 0.001 |
| Ridge Cox, 58 core features | 0.633 ± 0.002 |
| Boosted Cox stumps, 58 core features | 0.635 ± 0.002 |
| AFT boosting, 58 core features | 0.636 ± 0.004 |
| **Four-model ensemble, 58 core features** | **0.639 ± 0.003** (0.643 with more bagging seeds) |
| Hedge ensemble, 37 features (no prior-therapy) | 0.634 ± 0.004 |

Dropping the vitals, ECG and quality-of-life summaries was the largest single improvement (about +0.01 for both ridge and boosted models). Nested CV, which selects the feature-group subset inside each training fold, gives 0.632 for a single ridge model against 0.627 for the full feature set. The gain is therefore real but about half the raw subset-search figure (0.637), which was optimistic by selection. The same subset was chosen in 7 of 10 outer folds. Depth-2 trees (0.614–0.633) and AFT with a logistic distribution (0.615) were not better than the simple versions: the signal is close to additive.

### 3.2 Is the improvement real? (paired bootstrap)
Ensemble − previous model: **+0.012** (95% CI −0.002 to +0.025; one-sided bootstrap p = 0.04). The ensemble is ahead in all four CV repeats (+0.009 to +0.016). This is suggestive evidence of an improvement, not proof: the interval touches zero and model choices were made on the same data.

### 3.3 Discrimination
Pooled out-of-fold C = 0.642 (bootstrap 95% CI 0.618–0.664). Uno's C (less sensitive to the censoring distribution) is 0.651, 0.647, 0.636 and 0.631 at 2, 3, 4 and 5 years. Cumulative/dynamic AUC is 0.70 at 1 year, 0.67 at 2, 0.69 at 3 and 0.65 at 4 years. Discrimination is moderate and stable over the horizons.

### 3.4 Risk groups (Figure r5)
| Quintile | n | events | 2-year PFS | 4-year PFS |
|---|---|---|---|---|
| 1 (lowest) | 230 | 81 | 81.6% (±2.7) | 61.0% (±3.6) |
| 2 | 229 | 94 | 72.7% | 53.9% |
| 3 | 229 | 130 | 63.7% | 35.3% |
| 4 | 229 | 137 | 58.4% | 36.5% |
| 5 (highest) | 229 | 164 | 40.5% (±3.4) | 20.4% (±3.0) |

Log-rank χ² = 124.2 (4 df, p < 1e-20); hazard ratio per quintile step 1.37 (1.29–1.45); Q5 vs Q1 3.56 (2.72–4.67). (Standard errors in parentheses.) These are out-of-fold risk groups.

### 3.5 Adjusted associations (Figure r2)
Hazard ratios from a multivariable Cox model (continuous covariates per SD). Covariates in which 97–99% of patients share one value (baseline stage, metastatic disease, receptor statuses 1 and 3, chemotherapy combination) were excluded because they are not estimable in this cohort (an initial fit including them gave unstable estimates, e.g. a hazard ratio of 14,606 for stage in one window).

| Covariate | HR (95% CI) | PH test p |
|---|---|---|
| Metastasis at masked site 4 | 1.88 (1.54–2.29) | 0.002 |
| Any prior systemic therapy | 1.68 (1.28–2.19) | 0.10 |
| ECOG ≥ 1 at last visit | 1.46 (1.23–1.73) | 0.73 |
| Age group (per SD) | 0.82 (0.74–0.90) | 0.33 |
| Time since diagnosis, log (per SD) | 0.82 (0.72–0.93) | 0.23 |
| Receptor status 2 positive | 0.71 (0.56–0.90) | 0.90 |
| Serious AE count, log (per SD) | 1.09 (1.00–1.18) | 0.64 |
| Metastatic sites (per SD) | 1.07 (0.98–1.16) | 0.03 |

The PH assumption holds for most covariates. The effect of metastasis at site 4 is clearly not constant (HR 2.71 in days 100–400, 1.62 in 400–900, 1.13 after 900), and the prior-therapy effect also attenuates (2.26 → 1.66 → 1.20), though its formal test is borderline. A single time-constant hazard ratio therefore overstates these two effects late in follow-up and understates them early. These are associations in observational data, not causal effects. The complete notebook (`novartis_complete.ipynb`) re-estimates this table with "any prior therapy" defined as any prior regimen record: it gives HR 1.80 (1.36–2.39) with PH p = 0.02, and the same attenuation over time (2.7 → 1.8 → 1.2), so the conclusion is unchanged. The hedge variant's gain over the previous model is small and not significant (+0.003, 95% CI −0.015 to +0.019). A first attempt at the PH test used a rank correlation of raw residuals, which was inflated for zero-heavy covariates; it is not used here.

### 3.6 What the model uses (Figure r3)
Mean |SHAP| from the boosted model: metastasis site 4 (18.6%), latest prior-therapy start (14.8%), age group (8.5%), last ECOG (7.7%), earliest prior-therapy start (6.5%), concomitant-medication count (5.6%). Dependence plots: site-4 metastasis adds about 0.52 to the log-hazard; more recent prior therapy raises risk monotonically; ECOG ≥ 1 raises risk with no further increase for higher grades; older age lowers it. Grouped permutation importance (25 folds, ridge + stumps proxy model; drop in C when a group is shuffled): baseline tabular 0.058 (0.049–0.067), prior therapy 0.042 (0.033–0.051), ECOG 0.017 (0.011–0.023). Gain/SHAP split credit among correlated first/last/mean/max summaries; the grouped analysis is the safer statement.

### 3.7 Shift stress test (Figure r4)
The most informative available shift axis is treatment history. Train on patients with prior systemic therapy and test on those without, and vice versa:

| Direction | Previous model | Ensemble (with prior-therapy) | Ensemble (no prior-therapy) |
|---|---|---|---|
| pretreated → treatment-naive | 0.584 | 0.612 | 0.609 |
| treatment-naive → pretreated | 0.584 | 0.616 | 0.621 |

The new ensemble transfers much better than the previous model. Removing prior-therapy features costs almost nothing in transfer and gives the best result in the harder direction. This test is a proxy; it does not replace validation on trial patients.

### 3.8 Negative results
19 engineered features (metastatic-site count, BMI, weight and QoL change, missingness flags, endocrine-only flag, and others) gave no gain. Deeper trees, an AFT logistic loss, and the high-dimensional count blocks did not help. Day-99 vitals, ECG and QoL summaries are not informative at this level of aggregation (individually 0.52–0.54 C).

## 4. Threats to validity
1. **Population shift (main).** No trial patients in training. ECG PR/QRS fields are always missing in trials (these fields were excluded); trial eligibility may change the distribution and sign of prior-therapy and other features.
2. **Selection optimism.** Nested CV shows about 0.005 of the subset-search gain is selection; the ensemble composition was also chosen on the same CV (top ensembles differ by < 0.001).
3. **Uncertainty.** The bootstrap 95% CI for C is about ±0.02; a public leaderboard of ≈ 320 patients will fluctuate by a similar amount.
4. **Censoring.** 47% censored. Harrell's C depends on follow-up; Uno's C gives the same conclusion.
5. **Missing data.** Median imputation (linear model) and native missing-value handling (trees) are simple; multiple imputation was not tried.
6. **Aggregation.** Weak longitudinal results may reflect crude summaries rather than absent signal; sequence or functional models could be tried.
7. **Associations are not causal.**

## 5. Recommendations
- Submit two final entries: `VARIANT = "full"` (CV ≈ 0.64) and `VARIANT = "hedge"` (≈ 0.63, best transfer in the stress test). If the leaderboard gap between them is small, prefer the hedge.
- Do not tune to the public leaderboard (≈ 35% of test patients).
- Next steps: multiple imputation; functional/sequence summaries of ECOG and QoL; calibrate trial-risk transport by down-weighting features whose distribution is most study-specific once the test schema is known.

## 7. Additional critical analyses (all 17 suggested checks)
Figures: `research/figures/r6_critical_checks.png`. Scripts: `research/exp8.py`, `exp8b.py`, `exp9.py`, `exp9b.py`; tables in `research/out/`. Numbers come from the experiment scripts; the notebook (section 4.7) re-runs lighter versions (fewer permutations and bootstraps), so values differ slightly.

### 7.1 Is the result real? (checks 1, 2, 4)
| # | Check | Result |
|---|---|---|
| 1 | **Label-permutation test** (20 shuffles of outcomes, full pipeline) | Null C = 0.499 (SD 0.015, max 0.524) vs real 0.646, about 9.6 SD above the null; no shuffle reached the real value (p ≤ 0.048, the minimum for 20 shuffles). The feature-group choice was made on the real labels before this test, so selection benefit is not included under the null; it is quantified in check 2. |
| 2 | **Fully nested CV** (inner CV picks feature set × model family; 2 repeats) | Nested C = 0.634 vs 0.638 for the best fixed configuration: selection optimism ≈ 0.004. The full-feature-set variants were chosen in 9 of 10 outer folds. |
| 4 | **Duplicates** | 0 exact duplicate feature rows; nearest-neighbour distance 0.51 (min), 0.85 (1st percentile), 4.7 (median) standard units. No near-copies straddling folds. |

### 7.2 Do we beat a simple model? (check 3)
A 6-variable clinical Cox model (age group, ECOG ≥ 1, ECOG missing, any prior therapy, metastasis site 4, time since diagnosis) reaches CV C = **0.630** against 0.643 for the ensemble: **Δ = +0.014 (95% CI −0.001 to +0.029)**. Adding the ensemble's out-of-fold score to the clinical model is significant (likelihood ratio χ² = 21.3, p = 4e-6; hazard ratio per SD of score 1.38, 1.20–1.58), so the ML score carries independent information, but most of the discrimination is available from a handful of clinical variables. *A simple model gets most of it.*

### 7.3 Trial-shift stress tests (checks 5, 6, 7, 14)
- **Masking test-fold features** (models trained on clean data; C): clean v1/full/hedge 0.636/0.644/0.636; 20% random masking 0.629/0.629/0.620; 50% masking 0.614/0.611/0.587; ECOG missing 0.630/0.638/0.633; prior-therapy features missing or "looks treatment-naive" 0.612/0.625/**0.636**. The `full` model loses about 0.02 if every patient looks treatment-naive; `hedge` is unaffected, but it is the most sensitive to random masking (0.587 at 50%). ("Missing" and "looks naive" give identical results because the signal sits in the timing features, which are missing in both.)
- **Eligibility-style pseudo-trial** (no prior systemic therapy, ECOG ≤ 1, postmenopausal; n = 430): C = 0.631 (0.592–0.674) vs 0.641 for all others (n = 716); `hedge` 0.621 vs 0.634. Intervals overlap. The `hedge` also drops radiotherapy and surgery history, which may be why it is a little lower even where prior systemic therapy is constant.
- **Informative missingness:** only "any prior systemic therapy" is associated with outcome (HR 1.33, p = 0.001). Missingness of ECOG, ECG, QoL and vitals is uninformative (HR 0.92–1.01, p > 0.5); a model on missingness indicators alone scores 0.536 (just the prior-therapy flag). No evidence that follow-up missingness acts as a site or study proxy here.
- **Observation frequency:** visit counts alone give C = 0.506; removing the count features from the model changes C from 0.6407 to 0.6415. No leakage through how often patients were observed.

### 7.4 Statistical validity (checks 8, 9, 10, 11)
- **Informative censoring (8).** Age (HR 1.13 per bracket, p = 0.010) and ECOG ≥ 1 (1.10, p = 0.035) modestly predict censoring; the global likelihood-ratio test is χ² = 15.6 (6 df), p = 0.016. Recomputing Uno's C with covariate-dependent censoring weights changes it by ≤ 0.0006 (2 years 0.654 vs 0.653; 4 years 0.639 vs 0.639; 5 years 0.633 vs 0.634). Censoring depends a little on measured covariates but does not bias the C-index materially, assuming it depends on nothing unmeasured.
- **Competing risks (9).** Not testable: there is no death indicator. If deaths before progression are censored rather than counted, progression-free survival is partly mis-modelled; this should be checked against the data card.
- **Time-varying effects (10).** Specialised models do not beat the global one: early horizon (< 700 d) C 0.652 (global) vs 0.642 (early-specialised); late (landmark 700 d) 0.615 vs 0.593. Discrimination is lower late (0.615 vs 0.652), consistent with fading effects of site 4 and prior therapy. Restricted mean progression-free time to 4 years by risk quintile: 1195, 1122, 953, 888, 708 days.
- **Calibration and utility (11).** After recalibration on the same out-of-fold data (slope 0.46 per SD of the standardised score; this checks shape, not an independent test), predicted 2-year risks track observed Kaplan–Meier risks across deciles (e.g. 0.19 vs 0.15 lowest, 0.59 vs 0.66 highest). Decision curve: the ensemble has higher net benefit than treat-all from a 20% threshold (0.214 vs 0.208) and clearly above 25% (0.174 vs 0.156); compared with the clinical model it is ahead by 0.002–0.016 between thresholds 0.20 and 0.45, behind by 0.009 at 0.50 and ahead again at 0.55 (0.027 vs 0.007), i.e. a small and inconsistent advantage.

### 7.5 Subgroups, interactions, stability (checks 12, 13)
- **Subgroup C (out-of-fold, bootstrap 95% CI):** age < 50 **0.558 (0.486–0.631)**, 50–59 0.630, 60–69 0.651, 70–79 0.642, ≥ 80 0.673; pre/perimenopausal **0.584 (0.502–0.656)**, post 0.651; ECOG 0 / ≥ 1 / missing 0.646 / 0.630 / 0.642. The model is weakest in younger and pre/perimenopausal patients. The cohort is 96% Caucasian (Black, Asian, Unknown groups too small), so an ethnic equity assessment is not possible.
- **Interactions** (likelihood-ratio tests, 1 df, Bonferroni 0.0083): age × prior therapy p = 0.64, ECOG × prior 0.87, site 4 × prior 0.16, age × ECOG 0.26, site 4 × ECOG 0.17, age × site 4 0.20. None significant.
- **Stability (40 bootstraps, out-of-bag C):** removing the baseline features hurts in 100% of bootstraps (−0.033); prior therapy 100% (−0.018); ECOG 77% (−0.004); removing the vitals helps in 75% (+0.005), the quality-of-life features in 93% (+0.006); ECG is neutral (40%). Top-10 gain inclusion: first/last prior-therapy start 100%/95%, prior-therapy-stopped-for-progression 82%, last ECOG 78%, mean/max/change ECOG 62–65%, age 38%.

### 7.6 Data volume and planning (checks 15, 16)
- **Learning curve (15).** C rises from 0.605 (183 training patients) to 0.632 (458), 0.635 (779) and 0.637 (916): increments shrink to about +0.003 to +0.005 per 300 patients, so richer models are unlikely to help without more data.
- **Leaderboard noise (16, registry proxy).** The standard deviation of C is 0.021 on 320 patients, 0.015 on 600 and 0.013 on 920. The standard deviation of the full-minus-hedge difference is 0.011 (n = 320); the probability the full model scores above the hedge is 0.82 (n = 320), 0.90 (n = 600), 0.94 (n = 920). A public-leaderboard gap under about 0.02 between the two is noise.

### 7.7 Plausibility (check 17; qualitative, no literature was looked up)
ECOG ≥ 1, more recent prior therapy and site-4 metastasis raise risk, and receptor 2 positivity and older age lower it. ECOG and a more heavily pretreated course raising risk is the expected general direction. The age direction and the clinical meaning of the masked site and receptor fields need to be verified against published sources before any clinical statement. Prior therapy is also a treatment-line proxy that may not transfer to trials.

### 7.8 What changes in the recommendations
1. Keep both submissions. Because a public-board gap under about 0.02 is noise and the `full` model is the one that degrades when patients look treatment-naive, use the hedge if the two scores are close.
2. State a simple clinical Cox model (C ≈ 0.63) as the benchmark; the ensemble's gain over it is small.
3. Report the weaker performance in patients under 50 and in pre/perimenopausal women.
4. Verify with the host how deaths are handled in PROGRESS.

## 6. Reproducibility
`research/lib.py` (harness), `exp1.py`–`exp7.py` (experiments), `figs.py` (figures), `research/out/` (tables). Seeds: CV splits 100–102/200–203 (fixed), bootstrap 0/1. Packages: pandas, numpy, scipy, scikit-learn, xgboost, statsmodels. Competition data are not included here and may not be redistributed.
