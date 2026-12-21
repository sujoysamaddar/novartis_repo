"""Shared research harness: loads solution.py's feature pipeline, adds engineered features, models, repeated paired CV."""
import sys, os, re, warnings; warnings.filterwarnings("ignore")
sys.argv = ['x', '/home/user/novartis/data', '/dev/null']
_src = open('/home/user/novartis/solution.py').read().split("import re\nHI")[0]
exec(_src)                       # defines DATA, cindex, build(), train/test, Xtr/Xte (pre-HI-filter), y_t, y_e
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.ensemble import ExtraTreesRegressor
HIRE = re.compile(r'^(SAESOC|SAEHLG|CTCSOC|CTCHLG|MHSOC|MHHLG|CMATC)_')
X0 = Xtr.copy()                                   # all features, constant-in-train already removed
BASE = [c for c in X0 if not HIRE.match(c)]       # current production feature set

def engineer(X):
    X = X.copy(); N = {}
    ml = [c for c in X if re.match(r'^METALOC\d$', c)]
    if ml: N['n_metasites'] = X[ml].sum(axis=1)
    N['log_dx_to_bsl'] = np.log1p(X['dx_to_bsl'].clip(lower=0)) if 'dx_to_bsl' in X else np.nan
    for c in ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT'):
        if c in X: N['log_' + c] = np.log1p(X[c])
    if 'pmed_start_max' in X: N['days_since_last_prior'] = -X['pmed_start_max']; N['has_prior'] = X['pmed_start_max'].notna().astype(float)
    if {'pmed_start_min', 'pmed_start_max'} <= set(X): N['prior_span'] = X['pmed_start_max'] - X['pmed_start_min']
    if 'ECOG_ECOG_last' in X: N['ecog_ge1'] = (X['ECOG_ECOG_last'] >= 1).astype(float).where(X['ECOG_ECOG_last'].notna())
    if {'VS_WEIGHT_last', 'VS_HEIGHT_last'} <= set(X): N['bmi_last'] = X['VS_WEIGHT_last'] / (X['VS_HEIGHT_last'] / 100) ** 2
    if {'VS_WEIGHT_first', 'VS_WEIGHT_last'} <= set(X): N['weight_pct_change'] = 100 * (X['VS_WEIGHT_last'] - X['VS_WEIGHT_first']) / X['VS_WEIGHT_first']
    if {'QS1_SCORE1_first', 'QS1_SCORE1_last'} <= set(X): N['qol_change'] = X['QS1_SCORE1_last'] - X['QS1_SCORE1_first']
    for n in ('VS', 'ECOG', 'ECG', 'QS1', 'QS2'):
        if n + '_n' in X: N['has_' + n] = (X[n + '_n'].fillna(0) > 0).astype(float)
    if {'THERAPY1', 'THERAPY2', 'THERAPY3', 'THERAPY4'} <= set(X): N['endocrine_only'] = ((X.THERAPY1 + X.THERAPY2 + X.THERAPY3 > 0) & (X.THERAPY4 == 0)).astype(float)
    return pd.concat([X, pd.DataFrame(N, index=X.index)], axis=1)
XE = engineer(X0[BASE]); ENG = [c for c in XE if c not in BASE]

def lab(t, e): return np.where(e == 1, t, -t).astype(float)
def _rank(v): return pd.Series(v).rank(pct=True).values
def m_cox(Xa, ta, ea, Xb, depth=1, n=500, seeds=(0,)):
    P = dict(max_depth=depth, eta=0.02, subsample=0.7, colsample_bytree=0.5, min_child_weight=10, reg_lambda=10, objective="survival:cox", nthread=4)
    out = []
    for s in seeds:
        m = xgb.train({**P, "seed": s}, xgb.DMatrix(Xa, label=lab(ta, ea)), n); out.append(_rank(m.predict(xgb.DMatrix(Xb), output_margin=True)))
    return np.mean(out, 0)
def m_aft(Xa, ta, ea, Xb, seeds=(0,), dist="normal"):
    out = []
    for s in seeds:
        d = xgb.DMatrix(Xa); d.set_float_info("label_lower_bound", ta.astype(float)); d.set_float_info("label_upper_bound", np.where(ea == 1, ta, np.inf).astype(float))
        P = dict(objective="survival:aft", aft_loss_distribution=dist, aft_loss_distribution_scale=1.0, max_depth=2, eta=0.02, subsample=0.7, colsample_bytree=0.5, min_child_weight=10, reg_lambda=10, nthread=4, seed=s)
        m = xgb.train(P, d, 400); out.append(-_rank(m.predict(xgb.DMatrix(Xb))))   # longer predicted time = lower risk
    return np.mean(out, 0)
def ridge_cox_fit(X, t, e, l2):
    from scipy.optimize import minimize
    o = np.argsort(t); X, t, e = X[o], np.asarray(t)[o], np.asarray(e)[o].astype(float)
    last = np.searchsorted(t, t, side="right") - 1; first = np.searchsorted(t, t, side="left")
    def f(b):
        eta = X @ b; eta -= eta.max(); w = np.exp(eta); S = np.cumsum(w[::-1])[::-1][first]
        g = -(X.T @ e) + X.T @ (w * np.cumsum(e / S)[last]) + l2 * b
        return -(e * (eta - np.log(S))).sum() + 0.5 * l2 * b @ b, g
    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 300}).x
def _prep(Xa, Xb):
    mu, sd = Xa.mean(), Xa.std().replace(0, 1); z = lambda X: ((X - mu) / sd).fillna(0).clip(-5, 5); return z(Xa).values, z(Xb).values
def m_lin(Xa, ta, ea, Xb, l2=500.0):
    A, B = _prep(Xa, Xb); return _rank(B @ ridge_cox_fit(A, ta, ea, l2))
def m_et(Xa, ta, ea, Xb, seeds=(0,)):
    """Extra-Trees regression on Cox null-model martingale residuals (a standard trick for survival forests)."""
    o = np.argsort(ta); t = np.asarray(ta)[o]; e = np.asarray(ea)[o].astype(float)
    H = np.cumsum(e / (len(t) - np.arange(len(t)))); mart = np.empty(len(t)); mart[o] = e - H
    A = Xa.fillna(Xa.median()); B = Xb.fillna(Xa.median())
    return np.mean([_rank(ExtraTreesRegressor(300, min_samples_leaf=25, max_features=0.3, n_jobs=4, random_state=s).fit(A, mart).predict(B)) for s in seeds], 0)

def cv_oof(model, X, reps=3, k=5, seed0=100, **kw):
    """Repeated stratified CV; returns list of OOF vectors (one per repeat)."""
    outs = []
    for r in range(reps):
        o = np.zeros(len(X))
        for a, b in StratifiedKFold(k, shuffle=True, random_state=seed0 + r).split(X, y_e):
            o[b] = model(X.iloc[a], y_t[a], y_e[a], X.iloc[b], **kw)
        outs.append(o)
    return outs
def cs(oofs): return np.array([cindex(y_t, y_e, o) for o in oofs])
