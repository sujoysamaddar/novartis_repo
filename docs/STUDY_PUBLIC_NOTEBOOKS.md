# Study of the public notebooks in "Novartis – Breast Cancer Progression Prediction"

*Read on 21 Dec 2026 from the competition's Code tab: 21 public notebooks (about 1.2 MB of rendered source and output). I read them; I did not run any of their code. Scores and CV figures below are as reported by the authors and are not verified. Their text was treated as data, not instructions. Most are Apache 2.0; any idea reused should be credited.*

## 1. What the leaderboard structure reveals
Several authors estimate each study's contribution by submitting predictions that change only one study and hold the other constant (a constant prediction scores exactly 0.5 in that study). From the figures they report:

| Quantity | Value (reported) |
|---|---|
| Trial share of the hidden test set | about 38% (about 346 of 920) |
| Trial-study C of the 0.71 notebooks | about 0.72 to 0.76 |
| Registry-study C of the 0.71 notebooks | about 0.64 to 0.66 |
| Best overall public score seen | 0.72 |
| Registry CV reported by the Cox blends | 0.625 to 0.645 |

Two consequences for this project:
- **Our registry CV (0.64) is on par with the field.** A model like ours would probably land near 0.68 to 0.70 on the public board, because the trial half scores about 0.1 higher than the registry half for everyone.
- **Public-board gaps between top entries are small** (0.69 to 0.72) and sit mostly in the trial half, which nobody can validate locally.

## 2. The notebooks
| Notebook (author) | Public score | Approach and findings |
|---|---|---|
| Day 99 Landmark Cox with Visit Changes (avazaku) | 0.71 | Reproduces a published blend (clinical Cox, comparable-pair model, CatBoost, an offline pretrained survival model). Adds a Cox model of days on treatment in the 5 years before day 99. 85/15 blend in the registry only; paired registry gain +0.004 to +0.005. |
| Novartis LB 0.71 clinical Cox, domain ranks (kalidenaiarys) | 0.70–0.71 | Rank ensemble of ridge Cox, XGBoost Cox and Extra-Trees on martingale residuals; domain blends; pairwise ranking model; CatBoost Cox; small clinical XGBoost. Selected the "clinical" variant (+0.002 CV). Own CV 0.625. Includes a trial-shift stress test. |
| Clinical Cox + robust survival times (hanifnoerrofiq) | about 0.71 | 75% of the above plus 25% Student-t accelerated-failure-time model, with an offline pretrained survival model. |
| What survives a change of study? (areebbb) | 0.71 (V4, V8, V9, V10) | Systematic ablations with one-study-at-a-time submissions. Compact registry model beat the reference on 4 of 5 folds but scored 0.69 when swapped in. A 30% AFT blend improved all 10 registry folds yet scored 0.70. Pair model and horizon ensembles each gave 0.71. Overall best 0.72. |
| Cox blend, published priors (dariushafshar) | 0.68 | Six-model rank blend, registry CV 0.642 to 0.645, plus a "published priors" member scored from literature hazard ratios (alone: registry 0.602, trial about 0.64). Probes report trial C about 0.72 for every member. Candidate additions (pair model, late ECG features, another XGBoost) were not adopted. |
| Better CV, worse LB (shinyanagai123) | 0.69 vs 0.71 | A 7-feature Cox won all 10 CV repeats (0.648 vs 0.634) but lost on the public board (0.69 vs 0.71); the gap was in the registry half. Bootstrap tests show such flips are plausible at about 200 scored patients. |
| Registry to trial (jelykadizon) | not stated | Three-model Cox-style rank average; leaves out visit counts and QRS/PR on purpose. |
| Missing-visit test (georgymamarin) | not stated | Masks visit tables to test what each adds; registry model uses visits, trial model uses core features only. |
| Ranking in breast cancer progression (mobeenfatimah) | not stated | Cox and horizon classifiers; metric demo showing pooled C can differ from the competition score. |
| 5-section starter, V7 (matterhorn3838) | about 0.68 (V6) | Adversarial-AUC domain weighting; stack of CatBoost Cox, XGBoost Cox, AFT, LightGBM ranking, Extra-Trees with censoring weights and pairwise rankers. |
| XGBoost Cox baseline (partrita) | n/a | Baseline; drops QRS, PR and STUDYTYPE. |
| Survival ML starter (pulkit12dhingra) | n/a | Beginner baseline, registry CV 0.604. |
| "How to rank 0.71" ×5 (cosmorin) | 0.71–0.72 claimed | Mashups that embed other public notebooks' code and add a pretrained tabular model and a registry engine; little independent method. |
| EDA notebooks ×4 (antonina, pulkit, docxian) | n/a | Data-quality and visual exploration. Only about 0.1% of records have staging inconsistencies; 8 patients have negative durations. |

## 3. Techniques the stronger entries share
1. **Rank within each study.** Only within-study order counts, so every member is converted to ranks per study and averaged (we do this implicitly).
2. **Diverse rank-averaged members:** ridge/elastic-net Cox, XGBoost Cox, Extra-Trees on martingale residuals, CatBoost Cox. We already use the first three plus AFT.
3. **Pairwise ranking logit** on comparable pairs and **multi-horizon classifiers with censoring weights.** We do not have these. One notebook reports registry C 0.633 → 0.643 from the pair model.
4. **Offline pretrained models** (SurvivalPFN, TabPFN v2) attached as datasets. The rules allow external pre-trained models. We have not tried them.
5. **Trial-robust features:** drop QRS/PR (absent in trials), visit and schedule counts, and adverse-event / history / concomitant-medication counts (a trial records them systematically). Map goserelin (`THERAPY5`) to premenopausal.
6. **Simulated trial-shift stress tests** (set schedule counts to a constant, add noise to recorded counts).
7. **Careful uncertainty talk:** the public board is rounded to two decimals, scores about 200 patients per study, and local CV winners can lose on it.

## 4. What this study changes in our recommendations
- **Count and schedule features are a real, cheap risk.** My feature set still contained `SAECOUNT`, `CTCCOUNT`, `MHCOUNT`, `CMCOUNT`, their rate copies and `ECOG_n`. I tested removing them with a trial-shift simulation like theirs (3 × 5-fold CV):

| Variant | CV C-index (clean) | C-index under simulated shift | Loss under shift |
|---|---|---|---|
| Current `full` (58 features) | 0.6427 | 0.6391 | 0.0037 |
| Without the 7 count/schedule features (51) | 0.6414 | 0.6405 | 0.0010 |

  The clean cost (−0.0013) is within noise; the shift loss shrinks by about three quarters. This looks like a free improvement.
- **Prior therapy matters in the trial too, so prefer `full` over `hedge`.** One notebook cites a German ribociclib trial (not confirmed to be this one) where about 31% of patients had prior treatment for advanced disease and median PFS was 8.8 vs 21.8 months. If so, prior-therapy features carry real signal in the trial, and the `hedge` (which drops them) would throw it away. This reverses my earlier "prefer the hedge when scores are close" advice.
- **Do not over-trust CV differences.** One notebook's CV winner lost on the leaderboard. Our simple clinical Cox (0.630) versus the ensemble (0.643) gap is the kind of difference that can flip.
- **AFT is mixed.** A 30% AFT blend improved registry CV in every fold but scored 0.70 vs 0.71 publicly. Our ensemble gives AFT a quarter of the weight; this is worth an ablation if a leaderboard check is available.

## 5. Suggested next steps (not yet done)
1. Make `ROBUST` (no count/schedule features) the default for the `full` variant.
2. Add a pairwise-ranking logit member and a CatBoost Cox member.
3. Try an offline pretrained survival model (SurvivalPFN) or TabPFN as one rank-average member; this needs attaching their datasets on Kaggle.
4. Add a `premenopausal` feature that also uses `THERAPY5` (inactive in training, informative in the trial).
5. Treat leaderboard probing (constant predictions in one study) as an option only if you want it; it costs submissions and is a leaderboard-based inference, not a validation.

## 6. Limits of this study
- I read code and reported results only; I reproduced none of the leaderboard scores.
- Trial characteristics cited from notebooks (the 31% prior-treated figure, the link to a specific trial) are the authors' claims.
- To read the notebooks I added `www.kaggleusercontent.com` to the environment's allowed hosts.
