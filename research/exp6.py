from lib import *
from lib import _rank
import statsmodels.api as sm, json, pickle
from scipy import stats
OUT = '/home/user/novartis/research/out/'
exec(open('exp5c.py').read().split("# PH check")[0].replace("from lib import *", ""))
# ---- Grambsch-Therneau-type PH test: scaled Schoenfeld residuals vs rank(time); slope test
b = ph.params; w = np.exp(X.values @ b); ev = np.where(y_e == 1)[0]; res = np.zeros((len(y_t), len(keep)))
for i in ev:
    m = y_t >= y_t[i]; res[i] = X.values[i] - (w[m, None] * X.values[m]).sum(0) / w[m].sum()
V = ph.cov_params(); d = len(ev); sc = b + d * res[ev] @ V          # scaled residuals
g = stats.rankdata(y_t[ev]); out = []
for j, c in enumerate(keep):
    sl = stats.linregress(g, sc[:, j]); out.append((sl.pvalue, sl.rvalue))
hr = pd.read_csv(OUT + 'hazard_ratios.csv'); hr["PH_rho"] = [round(o[1], 3) for o in out]; hr["PH_p"] = [o[0] for o in out]
chi = 0.0  # global test: sum of per-covariate squared z is not valid (correlated); report per-covariate only
print(hr[["covariate", "HR", "lo", "hi", "p", "PH_rho", "PH_p"]].round(4).to_string(index=False)); hr.to_csv(OUT + 'hazard_ratios.csv', index=False)
# ---- SHAP-style contributions from the boosted Cox stumps (xgboost pred_contribs = exact tree SHAP)
core = [c for c in BASE if not c.startswith(("ECG_","QS1_","QS2_","VS_"))]; XC = XE[core]
Pm = dict(max_depth=1, eta=0.02, subsample=0.7, colsample_bytree=0.5, min_child_weight=10, reg_lambda=10, objective="survival:cox", nthread=4)
mdl = [xgb.train({**Pm, "seed": s}, xgb.DMatrix(XC, label=lab(y_t, y_e)), 500) for s in range(5)]
C = np.mean([m.predict(xgb.DMatrix(XC), pred_contribs=True)[:, :-1] for m in mdl], 0)
imp = pd.DataFrame({"feature": core, "mean_abs_shap": np.abs(C).mean(0)}).sort_values("mean_abs_shap", ascending=False); imp["share_pct"] = (100 * imp.mean_abs_shap / imp.mean_abs_shap.sum()).round(1)
print(imp.head(12).round(4).to_string(index=False)); imp.head(20).to_csv(OUT + 'shap_importance.csv', index=False)
dep = []
for f in imp.feature.head(6):
    x = XC[f].values; ok = ~np.isnan(x); qs = np.unique(np.nanquantile(x, np.linspace(0, 1, 7)))
    if len(qs) < 3: qs = np.unique(x[ok])
    bi = np.clip(np.digitize(x, qs[1:-1]), 0, None); 
    for k in np.unique(bi[ok]): mk = ok & (bi == k); dep.append((f, round(float(np.mean(x[mk])), 3), round(float(C[mk, core.index(f)].mean()), 4), int(mk.sum())))
    if (~ok).any(): dep.append((f, np.nan, round(float(C[~ok, core.index(f)].mean()), 4), int((~ok).sum())))
pd.DataFrame(dep, columns=["feature", "x_mean", "shap_mean", "n"]).to_csv(OUT + 'shap_dependence.csv', index=False)
# ---- grouped permutation importance with CI on the final OOF-scored ensemble (repeat-wise, ridge+stumps proxy for speed)
groups = {"Prior therapy": [c for c in core if c.startswith(("pmed","rad_","sur_"))], "ECOG": [c for c in core if c.startswith("ECOG_")],
          "Baseline tabular": [c for c in core if not c.startswith(("pmed","rad_","sur_","ECOG_"))]}
def pred(Xa, ta, ea, Xb): return (m_lin(Xa, ta, ea, Xb, l2=500.0) + m_cox(Xa, ta, ea, Xb, seeds=(0,1))) / 2
rng = np.random.default_rng(0); perm = {k: [] for k in groups}; base_c = []
for rep in range(5):
    for a, bidx in StratifiedKFold(5, shuffle=True, random_state=300 + rep).split(XC, y_e):
        Xa, Xb = XC.iloc[a], XC.iloc[bidx]; p0 = pred(Xa, y_t[a], y_e[a], Xb); c0 = cindex(y_t[bidx], y_e[bidx], p0); base_c.append(c0)
        for k, cols in groups.items():
            Xp = Xb.copy(); sh = rng.permutation(len(Xp)); Xp[cols] = Xb[cols].values[sh]
            perm[k].append(c0 - cindex(y_t[bidx], y_e[bidx], pred(Xa, y_t[a], y_e[a], Xp)))
pi = pd.DataFrame([{"group": k, "drop_in_C": float(np.mean(v)), "se": float(np.std(v) / np.sqrt(len(v))), "lo": float(np.mean(v) - 1.96 * np.std(v) / np.sqrt(len(v))), "hi": float(np.mean(v) + 1.96 * np.std(v) / np.sqrt(len(v)))} for k, v in perm.items()])
print("grouped permutation importance (fold-level, 25 folds):\n", pi.round(4).to_string(index=False)); pi.to_csv(OUT + 'perm_importance.csv', index=False)
