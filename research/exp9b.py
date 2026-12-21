from lib import *
from lib import _rank
import json, statsmodels.api as sm, time, itertools
from scipy import stats
OUT = '/home/user/novartis/research/out/'; res = {}; t0 = time.time()
FOLLOW = ("ECG_", "QS1_", "QS2_", "VS_"); PRI = ("pmed", "rad_", "sur_")
FULL = [c for c in BASE if not c.startswith(FOLLOW)]; HEDGE = [c for c in FULL if not c.startswith(PRI)]
def fast(Xa, ta, ea, Xb): return (m_lin(Xa, ta, ea, Xb) + m_cox(Xa, ta, ea, Xb, seeds=(0,1))) / 2
def ens(Xa, ta, ea, Xb): return np.mean([m_lin(Xa, ta, ea, Xb), m_cox(Xa, ta, ea, Xb, seeds=(0,1,2)), m_et(Xa, ta, ea, Xb, seeds=(0,)), m_aft(Xa, ta, ea, Xb, seeds=(0,))], 0)
oofs = cv_oof(ens, XE[FULL], reps=3, seed0=100); oe = np.mean([_rank(o) for o in oofs], 0); print("full OOF C %.4f (%.0fs)" % (cindex(y_t, y_e, oe), time.time() - t0), flush=True)

q = pd.qcut(pd.Series(oe).rank(method="first"), 5, labels=False).values; tau = 1460; grid = np.arange(0, tau + 1, 5); rm = []
for k in range(5):
    m = q == k; tt = y_t[m]; ee = y_e[m]; s = 1.0; S = []; ks = np.unique(tt[ee == 1])
    for g in grid:
        s_ = 1.0
        for u in ks:
            if u > g: break
            n = (tt >= u).sum(); d = ((tt == u) & (ee == 1)).sum(); s_ *= 1 - d / n
        S.append(s_ if g >= 100 else 1.0)
    rm.append({"quintile": k + 1, "RMST_4y_days": float(np.trapezoid(S, grid))})
rmd = pd.DataFrame(rm); print("   RMST to 4 years by quintile (days):", rmd.RMST_4y_days.round(0).tolist()); rmd.to_csv(OUT + 'rmst.csv', index=False)
# ---------- 11. calibration + decision curve (2-year), OOF score
z = (oe - oe.mean()) / oe.std(); ph = sm.PHReg(y_t, z[:, None], status=y_e, ties="breslow").fit(disp=0)
H0f = ph.baseline_cumulative_hazard_function[0]; H2 = float(H0f(730)); pred2 = 1 - np.exp(-H2 * np.exp(ph.params[0] * z))
def km_at(t, e, at):
    s = 1.0; var = 0.0
    for u in np.unique(t[e == 1]):
        if u > at: break
        n = (t >= u).sum(); d = ((t == u) & (e == 1)).sum(); s *= 1 - d / n; var += d / (n * max(n - d, 1))
    return 1 - s, s * np.sqrt(var)
dec = pd.qcut(pd.Series(pred2).rank(method="first"), 10, labels=False).values; cal = []
for k in range(10):
    m = dec == k; o_, se = km_at(y_t[m], y_e[m], 730); cal.append({"decile": k + 1, "pred": float(pred2[m].mean()), "obs": float(o_), "se": float(se), "n": int(m.sum())})
cal = pd.DataFrame(cal); print("11 CALIBRATION (2y progression risk): slope of score in Cox = %.3f" % ph.params[0]); print(cal.round(3).to_string(index=False)); cal.to_csv(OUT + 'calibration.csv', index=False)
clin = pd.DataFrame({"age": XE.AGEGROUP, "ecog": (XE.ECOG_ECOG_last >= 1).astype(float), "prior": (XE.pmed_n > 0).astype(float), "site4": XE.METALOC4, "dx": np.log1p((-XE.STAGEINITDAY).clip(lower=0))}).fillna(0); oc = np.mean([_rank(o) for o in cv_oof(lambda a, t, e, b: m_lin(a, t, e, b, l2=1.0), clin, reps=3, seed0=100)], 0)
def nb_curve(score, pts):
    out = []
    for pt in pts:
        thr = np.quantile(score, 1 - 0.0) if False else None
    return out
pts = np.arange(0.1, 0.61, 0.05); rows = []
ev2 = km_at(y_t, y_e, 730)[0]
for pt in pts:
    row = {"threshold": float(pt), "treat_all": ev2 - (1 - ev2) * pt / (1 - pt), "treat_none": 0.0}
    for nm, sc in (("ensemble", pred2), ("clinical", None)):
        if sc is None:
            zc = (oc - oc.mean()) / oc.std(); pc = sm.PHReg(y_t, zc[:, None], status=y_e, ties="breslow").fit(disp=0); sc = 1 - np.exp(-float(pc.baseline_cumulative_hazard_function[0](730)) * np.exp(pc.params[0] * zc))
        hi = sc >= pt
        if hi.sum() < 20: row[nm] = np.nan; continue
        r_, _ = km_at(y_t[hi], y_e[hi], 730); row[nm] = hi.mean() * (r_ - (1 - r_) * pt / (1 - pt))
    rows.append(row)
dc = pd.DataFrame(rows); print("11b DECISION CURVE (net benefit, 2y):\n", dc.round(4).to_string(index=False)); dc.to_csv(OUT + 'decision_curve.csv', index=False)
res["calib_slope"] = float(ph.params[0]); json.dump(res, open(OUT + 'results3b.json', 'w'), indent=1, default=float); print("done %.0fs" % (time.time() - t0))
