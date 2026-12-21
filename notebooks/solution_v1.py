"""Novartis breast cancer PFS - Day-99 landmark risk ranking.
Usage: python solution.py [DATA_DIR] [OUT_CSV]   (on Kaggle: /kaggle/input/novartis-breastcancer)
"""
import os, sys
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import StratifiedKFold

DATA = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input/novartis-breastcancer"
OUT = sys.argv[2] if len(sys.argv) > 2 else "submission.csv"
TABLES = {"VS": ["HRTRATE","DIABP","SYSBP","WEIGHT","HEIGHT"], "ECOG": ["ECOG"],
          "ECG": ["QTCFTIME","QTINTERV","QTINTERCAT","RRINTERV","EGHEARTRAT"],  # QRS/PR dropped: missing for trials
          "QS1": ["SCORE1","SCORE2","SCORE3"], "QS2": ["SCORE4","SCORE5"]}
DAYCOL = {"VS":"VSTESTDAY","ECOG":"ECOGDAY","ECG":"ECGDAY","QS1":"QSDAY","QS2":"QSDAY"}

def cindex(t, e, r):
    """Harrell C as in the competition (ties in risk = 0.5, equal-time event pairs excluded)."""
    t, e, r = map(np.asarray, (t, e, r)); num = den = 0.0
    for i in np.where(e == 1)[0]:
        m = (t > t[i]) | ((t == t[i]) & (e == 0))
        den += m.sum(); num += (r[i] > r[m]).sum() + 0.5 * (r[i] == r[m]).sum()
    return num / den if den else np.nan

def score(df, pred):
    cs = [cindex(g.PROGRESSDAY, g.PROGRESS, pred[g.index]) for _, g in df.groupby("STUDYTYPE")]
    return float(np.nanmean(cs))

def agg_table(split, name, ids):
    p = os.path.join(DATA, split, f"{name}.csv")
    out = pd.DataFrame(index=ids)
    if not os.path.exists(p): return out
    d = pd.read_csv(p).sort_values(DAYCOL[name]); g = d.groupby("USUBJID")
    out[f"{name}_n"] = g.size()
    for c in TABLES[name]:
        if c not in d: continue
        out[f"{name}_{c}_last"] = g[c].last(); out[f"{name}_{c}_first"] = g[c].first()
        out[f"{name}_{c}_mean"] = g[c].mean(); out[f"{name}_{c}_max"] = g[c].max()
        out[f"{name}_{c}_min"] = g[c].min()
        out[f"{name}_{c}_delta"] = out[f"{name}_{c}_last"] - out[f"{name}_{c}_first"]
    return out.reindex(ids).drop(columns=[], errors="ignore")

def prior_feats(split, ids):
    out = pd.DataFrame(index=ids)
    p = os.path.join(DATA, split, "PriorMED.csv")
    if os.path.exists(p):
        d = pd.read_csv(p); g = d.groupby("USUBJID")
        out["pmed_n"] = g.size(); out["pmed_start_min"] = g.PTMEDSTARTDAY.min()
        out["pmed_start_max"] = g.PTMEDSTARTDAY.max()
        for k in range(1, 7): out[f"pmed_cls{k}"] = d[d.PTMEDNAM == k].groupby("USUBJID").size()
        for k in range(1, 5): out[f"pmed_resp{k}"] = d[d.PTMEDBRESP == k].groupby("USUBJID").size()
        out["pmed_prog_stop"] = d[d.PTMEDREAS == 1].groupby("USUBJID").size()
    p = os.path.join(DATA, split, "PriorRAD.csv")
    if os.path.exists(p):
        d = pd.read_csv(p); out["rad_n"] = d.groupby("USUBJID").size()
        for k in range(1, 7): out[f"rad_loc{k}"] = d[d.RADIOLOC == k].groupby("USUBJID").size()
    p = os.path.join(DATA, split, "PriorSUR.csv")
    if os.path.exists(p):
        d = pd.read_csv(p); out["sur_n"] = d.groupby("USUBJID").size()
        out["sur_resid"] = d[d.SURGERYRESIDIS == 1].groupby("USUBJID").size()
    cnt = [c for c in out if c.endswith("_n") or "cls" in c or "resp" in c or "loc" in c or c in ("sur_resid","pmed_prog_stop")]
    out[cnt] = out[cnt].fillna(0)
    return out.reindex(ids)

def build(split, base):
    ids = base.USUBJID.values
    X = base.set_index("USUBJID")
    parts = [X] + [agg_table(split, n, ids) for n in TABLES] + [prior_feats(split, ids)]
    X = pd.concat(parts, axis=1).copy()   # defragment before adding columns
    # engineered
    X["sae_rate"] = X.get("SAECOUNT", 0); X["ctc_rate"] = X.get("CTCCOUNT", 0)
    if {"STAGEINITDAY"} <= set(X): X["dx_to_bsl"] = -X.STAGEINITDAY
    return X

train = pd.read_csv(os.path.join(DATA, "train.csv")); test = pd.read_csv(os.path.join(DATA, "test.csv"))
Xtr, Xte = build("train", train.drop(columns=["PROGRESS","PROGRESSDAY"])), build("test", test)
y_t, y_e = train.PROGRESSDAY.values, train.PROGRESS.values
# Drop study-shift features: constant in train (study-specific aliases, STUDYTYPE) and anything missing in test.
drop = [c for c in Xtr if Xtr[c].nunique(dropna=True) <= 1] + ["STUDYTYPE"]
feats = [c for c in Xtr if c not in drop and c in Xte]
Xtr, Xte = Xtr[feats].astype(float), Xte.reindex(columns=feats).astype(float)
print(f"train {Xtr.shape}, test {Xte.shape}, event rate {y_e.mean():.2f}")

import re
HI = re.compile(r'^(SAESOC|SAEHLG|CTCSOC|CTCHLG|MHSOC|MHHLG|CMATC)_')   # high-dim sparse count blocks: no CV gain
feats = [c for c in Xtr if not HI.match(c)]; Xtr, Xte = Xtr[feats], Xte[feats]

def make_label(t, e): return np.where(e == 1, t, -t).astype(float)   # xgboost cox: negative = censored
TREE = dict(max_depth=1, eta=0.02, subsample=0.7, colsample_bytree=0.5, min_child_weight=10, reg_lambda=10)

def fit_predict(Xa, ta, ea, Xb, seeds=(0, 1, 2, 3, 4)):
    base = {"objective": "survival:cox", "nthread": 4}; lab = make_label(ta, ea); preds = []
    for s in seeds:   # boosted stumps (Cox)
        m = xgb.train({**TREE, **base, "seed": s}, xgb.DMatrix(Xa, label=lab), 500)
        preds.append(pd.Series(m.predict(xgb.DMatrix(Xb), output_margin=True)).rank(pct=True).values)
    tree_pred = np.mean(preds, axis=0)
    mu, sd = Xa.mean(), Xa.std().replace(0, 1)       # linear Cox on standardized, clipped features
    z = lambda X: ((X - mu) / sd).fillna(0).clip(-5, 5)
    lin = xgb.train({**base, "booster": "gblinear", "eta": 0.05, "lambda": 1, "alpha": 0}, xgb.DMatrix(z(Xa), label=lab), 60)
    lin_pred = pd.Series(lin.predict(xgb.DMatrix(z(Xb)), output_margin=True)).rank(pct=True).values
    return (tree_pred + lin_pred) / 2, m

if "--cv" in sys.argv or True:
    oof = np.zeros(len(Xtr)); sk = StratifiedKFold(5, shuffle=True, random_state=42); cs = []
    for tr, va in sk.split(Xtr, y_e):
        oof[va], _ = fit_predict(Xtr.iloc[tr], y_t[tr], y_e[tr], Xtr.iloc[va], seeds=(0,))
        cs.append(cindex(y_t[va], y_e[va], oof[va]))
    print("CV fold C-index:", np.round(cs, 4), "mean %.4f" % np.mean(cs), "| pooled OOF %.4f" % cindex(y_t, y_e, oof))

pred, last = fit_predict(Xtr, y_t, y_e, Xte)
imp = pd.Series(last.get_score(importance_type="gain")).sort_values(ascending=False)  # tree-model importance
print("Top predictors (gain):\n", imp.head(15).round(2).to_string())
sub = pd.DataFrame({"USUBJID": test.USUBJID.values, "prediction": pred})
assert sub.USUBJID.is_unique and np.isfinite(sub.prediction).all() and len(sub) == len(test)
sub.to_csv(OUT, index=False); print("wrote", OUT, sub.shape)
