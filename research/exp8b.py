from lib import *
from lib import _rank
import json, statsmodels.api as sm, time
from scipy import stats
OUT = '/home/user/novartis/research/out/'; res = {}
FOLLOW = ("ECG_", "QS1_", "QS2_", "VS_"); PRI = ("pmed", "rad_", "sur_")
FULL = [c for c in BASE if not c.startswith(FOLLOW)]; HEDGE = [c for c in FULL if not c.startswith(PRI)]
def ens(Xa, ta, ea, Xb): return np.mean([m_lin(Xa, ta, ea, Xb), m_cox(Xa, ta, ea, Xb, seeds=(0,1,2)), m_et(Xa, ta, ea, Xb, seeds=(0,)), m_aft(Xa, ta, ea, Xb, seeds=(0,))], 0)
def fast(Xa, ta, ea, Xb): return (m_lin(Xa, ta, ea, Xb) + m_cox(Xa, ta, ea, Xb, seeds=(0,1))) / 2
def v1(Xa, ta, ea, Xb): return (m_cox(Xa, ta, ea, Xb, seeds=(0,1,2)) + m_lin(Xa, ta, ea, Xb)) / 2
t0 = time.time()

oofs_ens = cv_oof(ens, XE[FULL], reps=3, seed0=100); oe = np.mean([_rank(o) for o in oofs_ens], 0)
clin = pd.DataFrame({"age": XE.AGEGROUP, "ecog_ge1": (XE.ECOG_ECOG_last >= 1).astype(float), "ecog_miss": XE.ECOG_ECOG_last.isna().astype(float), "has_prior": (XE.pmed_n > 0).astype(float),
                     "site4": XE.METALOC4, "log_dx": np.log1p((-XE.STAGEINITDAY).clip(lower=0))}).fillna(0)
Cm = (clin - clin.mean()) / clin.std().replace(0, 1)
# ---------- 8. informative censoring
cc_ = Cm.copy(); fc = sm.PHReg(y_t, cc_.values, status=1 - y_e, ties="breslow").fit(disp=0); cic = np.exp(fc.conf_int())
cens = pd.DataFrame({"covariate": clin.columns, "HR_for_censoring": np.exp(fc.params).round(3), "lo": cic[:, 0].round(3), "hi": cic[:, 1].round(3), "p": fc.pvalues.round(4)}); print(cens.to_string(index=False)); cens.to_csv(OUT + 'censoring_model.csv', index=False)
lrc = 2 * (fc.llf - fc.model.loglike(np.zeros(len(fc.params))) * 1.0); res["cens_global_LR"] = {"chi2": float(lrc), "df": int(Cm.shape[1]), "p": float(stats.chi2.sf(lrc, Cm.shape[1]))}; print("global LR test of covariates on censoring hazard: chi2=%.1f (df=%d) p=%.1e" % (lrc, Cm.shape[1], res["cens_global_LR"]["p"]))
H0c = fc.baseline_cumulative_hazard_function[0]; lp = Cm.values @ fc.params
def G_x(i, t): return float(np.exp(-float(H0c(t)) * np.exp(lp[i])))
def km_c(t, e):
    ts = np.unique(t); G = []; s = 1.0
    for u in ts: d = ((t == u) & (e == 0)).sum(); n = (t >= u).sum(); s *= 1 - d / n; G.append(s)
    G = np.array(G); return lambda x: G[np.maximum(np.searchsorted(ts, x, side="right") - 1, 0)]
Gk = km_c(y_t, y_e); un = {}
for tau in (730, 1460, 1825):
    wk = np.where((y_e == 1) & (y_t < tau), 1 / np.maximum(Gk(y_t), 1e-3) ** 2, 0.0); wc = np.array([1 / max(G_x(i, y_t[i]), 1e-3) ** 2 if (y_e[i] == 1 and y_t[i] < tau) else 0.0 for i in range(len(y_t))])
    def u(w):
        num = den = 0.0
        for i in np.where(w > 0)[0]: m = y_t > y_t[i]; den += w[i] * m.sum(); num += w[i] * ((oe[i] > oe[m]).sum() + .5 * (oe[i] == oe[m]).sum())
        return num / den
    un[tau] = (round(u(wk), 4), round(u(wc), 4))
print("Uno C (KM censoring weights vs covariate-dependent weights):", un); res["uno_cens"] = {str(k): v for k, v in un.items()}
# ---------- 16. leaderboard-noise simulation (registry OOF as proxy; real board is stratified over two study types)
ofull = oe; ohedge = np.mean([_rank(o) for o in cv_oof(ens, XE[HEDGE], reps=3, seed0=100)], 0); rng = np.random.default_rng(11); lbr = {}
for n in (320, 600, 920):
    a = []; b = []
    for _ in range(300):
        i = rng.integers(0, len(y_t), n); a.append(cindex(y_t[i], y_e[i], ofull[i])); b.append(cindex(y_t[i], y_e[i], ohedge[i]))
    a, b = np.array(a), np.array(b); lbr[n] = {"sd_full": float(a.std()), "sd_hedge": float(b.std()), "sd_diff": float((a - b).std()), "p_full_gt_hedge": float((a > b).mean())}
print("leaderboard-size noise (SD of C):", {k: (round(v['sd_full'], 3), round(v['sd_diff'], 3), round(v['p_full_gt_hedge'], 2)) for k, v in lbr.items()}, " (n, sd C, sd of full-hedge diff, P(full>hedge))")
res["lb"] = lbr; res["C_full_oof"] = float(cindex(y_t, y_e, ofull)); res["C_hedge_oof"] = float(cindex(y_t, y_e, ohedge))
json.dump(res, open(OUT + 'results2b.json', 'w'), indent=1, default=float); print("done %.0fs" % (time.time() - t0))
