from lib import *
from lib import _rank
import statsmodels.api as sm, json, pickle
from scipy import stats
OUT = '/home/user/novartis/research/out/'

# ---- SHAP-style contributions from the boosted Cox stumps (xgboost pred_contribs = exact tree SHAP)
core = [c for c in BASE if not c.startswith(("ECG_","QS1_","QS2_","VS_"))]; XC = XE[core]
Pm = dict(max_depth=1, eta=0.02, subsample=0.7, colsample_bytree=0.5, min_child_weight=10, reg_lambda=10, objective="survival:cox", nthread=4)
mdl = [xgb.train({**Pm, "seed": s}, xgb.DMatrix(XC, label=lab(y_t, y_e)), 500) for s in range(5)]
C = np.mean([m.predict(xgb.DMatrix(XC), pred_contribs=True)[:, :-1] for m in mdl], 0)
imp = pd.DataFrame({"feature": core, "mean_abs_shap": np.abs(C).mean(0)}).sort_values("mean_abs_shap", ascending=False); imp["share_pct"] = (100 * imp.mean_abs_shap / imp.mean_abs_shap.sum()).round(1)
print(imp.head(12).round(4).to_string(index=False)); imp.head(20).to_csv(OUT + 'shap_importance.csv', index=False)
dep = []
for f in imp.feature.head(6):
    x = XC[f].values; ok = ~np.isnan(x); u = np.unique(x[ok])
    if len(u) <= 8: bi = np.searchsorted(u, np.where(ok, x, u[0]))                      # few distinct values: one point per value
    else: qs = np.unique(np.nanquantile(x, np.linspace(0, 1, 7))); bi = np.digitize(x, qs[1:-1])
    for k in np.unique(bi[ok]): mk = ok & (bi == k); dep.append((f, round(float(np.mean(x[mk])), 3), round(float(C[mk, core.index(f)].mean()), 4), int(mk.sum())))
    if (~ok).any(): dep.append((f, np.nan, round(float(C[~ok, core.index(f)].mean()), 4), int((~ok).sum())))
pd.DataFrame(dep, columns=["feature", "x_mean", "shap_mean", "n"]).to_csv(OUT + 'shap_dependence.csv', index=False)
