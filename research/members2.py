"""New ensemble members (own implementations): pairwise ranking logit, IPCW horizon classifiers, CatBoost Cox."""
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
def _z(Xa, Xb):
    mu, sd = Xa.mean(), Xa.std().replace(0, 1); f = lambda X: ((X - mu) / sd).fillna(0).clip(-5, 5).values
    return f(Xa), f(Xb)
def _rank(v): return pd.Series(v).rank(pct=True).values
def comparable_pairs(t, e):
    t = np.asarray(t); e = np.asarray(e); I = []; J = []
    for i in np.where(e == 1)[0]:
        j = np.where((t > t[i]) | ((t == t[i]) & (e == 0)))[0]; I.append(np.full(len(j), i)); J.append(j)
    return np.concatenate(I), np.concatenate(J)
def m_pair(Xa, ta, ea, Xb, lam=0.05):
    A, B = _z(Xa, Xb); ii, jj = comparable_pairs(ta, ea); n = len(ta)
    def f(w):
        s = A @ w; d = s[ii] - s[jj]; p = expit(-d) / len(ii)
        g = -np.bincount(ii, p, n) + np.bincount(jj, p, n)
        return np.logaddexp(0, -d).mean() + 0.5 * lam * w @ w, A.T @ g + lam * w
    w = minimize(f, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 300}).x
    return _rank(B @ w)
def km_censor(t, e):
    ts = np.unique(t); G = []; s = 1.0
    for u in ts: d = ((t == u) & (e == 0)).sum(); n = (t >= u).sum(); s *= 1 - d / max(n, 1); G.append(s)
    G = np.array(G); return lambda x: np.maximum(G[np.maximum(np.searchsorted(ts, x, side="right") - 1, 0)], 0.05)
HORIZONS = (365, 730, 1095, 1460)
def _hor_data(ta, ea, h, G):
    ev = (ea == 1) & (ta <= h); ok = ev | (ta > h); w = 1.0 / G(np.minimum(ta, h)); return ev.astype(int), ok, w
def m_hor(Xa, ta, ea, Xb, C=0.02):
    from sklearn.linear_model import LogisticRegression
    A, B = _z(Xa, Xb); G = km_censor(ta, ea); out = []
    for h in HORIZONS:
        y, ok, w = _hor_data(ta, ea, h, G)
        if y[ok].sum() < 20 or (1 - y[ok]).sum() < 20: continue
        out.append(_rank(LogisticRegression(C=C, max_iter=500).fit(A[ok], y[ok], sample_weight=w[ok] / w[ok].mean()).predict_proba(B)[:, 1]))
    return np.mean(out, 0)
def m_horx(Xa, ta, ea, Xb, seeds=(0,)):
    import xgboost as xgb
    G = km_censor(ta, ea); out = []
    for s in seeds:
        for h in HORIZONS:
            y, ok, w = _hor_data(ta, ea, h, G)
            P = dict(objective="binary:logistic", max_depth=2, eta=0.03, subsample=0.7, colsample_bytree=0.5, min_child_weight=10, reg_lambda=10, nthread=4, seed=s)
            m = xgb.train(P, xgb.DMatrix(Xa[ok], label=y[ok], weight=w[ok] / w[ok].mean()), 250); out.append(_rank(m.predict(xgb.DMatrix(Xb))))
    return np.mean(out, 0)
def m_cat(Xa, ta, ea, Xb, seeds=(0,)):
    from catboost import CatBoostRegressor
    y = np.where(ea == 1, ta, -ta).astype(float); out = []
    for s in seeds:
        m = CatBoostRegressor(loss_function="Cox", iterations=360, depth=4, learning_rate=0.028, l2_leaf_reg=8, random_seed=s, thread_count=4, verbose=False, allow_writing_files=False)
        out.append(_rank(m.fit(Xa.values, y).predict(Xb.values)))
    return np.mean(out, 0)
