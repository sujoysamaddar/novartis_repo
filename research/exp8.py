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
# ---------- 4. duplicates
Xc = XE[FULL]; dup = Xc.duplicated(keep=False).sum(); print("exact duplicate feature rows (core set):", int(dup))
Z = ((Xc - Xc.mean()) / Xc.std().replace(0, 1)).fillna(0).clip(-5, 5).values
from sklearn.neighbors import NearestNeighbors
d, ix = NearestNeighbors(n_neighbors=2).fit(Z).kneighbors(Z); nn = d[:, 1]
print("nearest-neighbour distance quantiles (std. units): min %.2f, 1%% %.2f, 5%% %.2f, median %.2f" % (nn.min(), *np.percentile(nn, [1, 5, 50])))
close = nn < np.percentile(nn, 50) * 0.1; res["dup"] = {"exact_dup_rows": int(dup), "nn_min": float(nn.min()), "nn_p1": float(np.percentile(nn, 1)), "nn_median": float(np.median(nn)), "n_very_close": int(close.sum())}
if close.sum(): same = np.mean([(abs(y_t[i] - y_t[ix[i, 1]]) < 30) for i in np.where(close)[0]]); print("very close pairs:", int(close.sum()), "| share with outcome time within 30 d:", round(float(same), 2))
# ---------- 1. label permutation test (full ensemble, 5-fold, 1 repeat each)
def cvc(fn, X, t, e, seed=100):
    o = np.zeros(len(X))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, e): o[b] = fn(X.iloc[a], t[a], e[a], X.iloc[b])
    return cindex(t, e, o)
real = cvc(ens, XE[FULL], y_t, y_e); rng = np.random.default_rng(7); null = []
for k in range(20):
    p = rng.permutation(len(y_t)); null.append(cvc(ens, XE[FULL], y_t[p], y_e[p], seed=100 + k))
null = np.array(null); res["perm"] = {"real": float(real), "null_mean": float(null.mean()), "null_sd": float(null.std()), "null_max": float(null.max()), "p": float((1 + (null >= real).sum()) / (1 + len(null)))}
print("PERMUTATION: real C=%.4f | null mean %.4f sd %.4f max %.4f | p=%.3f   (%.0fs)" % (real, null.mean(), null.std(), null.max(), res["perm"]["p"], time.time() - t0))
# ---------- 3. simple clinical Cox vs ensemble; incremental value
clin = pd.DataFrame({"age": XE.AGEGROUP, "ecog_ge1": (XE.ECOG_ECOG_last >= 1).astype(float), "ecog_miss": XE.ECOG_ECOG_last.isna().astype(float), "has_prior": (XE.pmed_n > 0).astype(float),
                     "site4": XE.METALOC4, "log_dx": np.log1p((-XE.STAGEINITDAY).clip(lower=0))}).fillna(0)
oofs_ens = cv_oof(ens, XE[FULL], reps=3, seed0=100); oofs_clin = cv_oof(lambda Xa, ta, ea, Xb: m_lin(Xa, ta, ea, Xb, l2=1.0), clin, reps=3, seed0=100)
ce, cc = cs(oofs_ens), cs(oofs_clin); print("clinical 6-variable Cox CV C: %s mean %.4f | ensemble %s mean %.4f" % (np.round(cc, 4), cc.mean(), np.round(ce, 4), ce.mean()))
oe, oc = np.mean([_rank(o) for o in oofs_ens], 0), np.mean([_rank(o) for o in oofs_clin], 0); rng = np.random.default_rng(2); dl = []
for _ in range(400):
    i = rng.integers(0, len(y_t), len(y_t)); dl.append(cindex(y_t[i], y_e[i], oe[i]) - cindex(y_t[i], y_e[i], oc[i]))
d0 = cindex(y_t, y_e, oe) - cindex(y_t, y_e, oc)
Cm = clin.copy(); Cm = (Cm - Cm.mean()) / Cm.std().replace(0, 1)
f1 = sm.PHReg(y_t, Cm.values, status=y_e, ties="breslow").fit(disp=0); Cm2 = np.column_stack([Cm.values, (oe - oe.mean()) / oe.std()]); f2 = sm.PHReg(y_t, Cm2, status=y_e, ties="breslow").fit(disp=0)
lr = 2 * (f2.llf - f1.llf); res["clin"] = {"C_clin": float(cc.mean()), "C_ens": float(ce.mean()), "delta": float(d0), "delta_ci": np.percentile(dl, [2.5, 97.5]).tolist(), "p_delta_le0": float((np.array(dl) <= 0).mean()),
  "LR_chi2": float(lr), "LR_p": float(stats.chi2.sf(lr, 1)), "score_HR_per_SD": float(np.exp(f2.params[-1])), "score_HR_ci": np.exp(f2.conf_int()[-1]).tolist()}
print("ENS - CLINICAL = %+.4f (95%% CI %+.4f..%+.4f); LR test of ML score added to clinical model: chi2=%.1f p=%.1e; HR per SD of score %.2f (%.2f-%.2f)" % (d0, *np.percentile(dl, [2.5, 97.5]), lr, stats.chi2.sf(lr, 1), np.exp(f2.params[-1]), *np.exp(f2.conf_int()[-1])))
# ---------- 5. trial-mimic stress: mask test-fold features, models trained clean (fast proxy)
prior_cols = [c for c in XE if c.startswith(PRI)]; ecog_cols = [c for c in XE if c.startswith("ECOG_")]
def scen(Xb, name, rng):
    X = Xb.copy()
    if name == "none": return X
    if name.startswith("mcar"):
        fr = float(name[4:]) / 100; M = rng.random(X.shape) < fr; return X.mask(M)
    if name == "ecog_missing": X[[c for c in ecog_cols if c in X]] = np.nan; return X
    if name == "prior_missing": X[[c for c in prior_cols if c in X]] = np.nan; return X
    if name == "prior_none":
        for c in [c for c in prior_cols if c in X]: X[c] = 0.0 if (c.endswith("_n") or "cls" in c or "resp" in c or "loc" in c or c in ("sur_resid", "pmed_prog_stop")) else np.nan
        return X
scens = ["none", "mcar20", "mcar50", "ecog_missing", "prior_missing", "prior_none"]; sets = {"v1 (151 feats)": (v1, [c for c in BASE]), "v2 full": (fast, FULL), "v2 hedge": (fast, HEDGE)}
rows = []
for sname, (fn, cols) in sets.items():
    for sc in scens:
        rng = np.random.default_rng(5); o = np.zeros(len(XE))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=100).split(XE, y_e):
            Xb = scen(XE.iloc[b][cols], sc, rng); o[b] = fn(XE.iloc[a][cols], y_t[a], y_e[a], Xb)
        rows.append({"model": sname, "scenario": sc, "C": cindex(y_t, y_e, o)})
mk = pd.DataFrame(rows); mkp = mk.pivot(index="scenario", columns="model", values="C").loc[scens]; print(mkp.round(4).to_string()); mk.to_csv(OUT + 'masking_stress.csv', index=False); print("(%.0fs)" % (time.time() - t0))
# ---------- 8. informative censoring
cc_ = Cm.copy(); fc = sm.PHReg(y_t, cc_.values, status=1 - y_e, ties="breslow").fit(disp=0); cic = np.exp(fc.conf_int())
cens = pd.DataFrame({"covariate": clin.columns, "HR_for_censoring": np.exp(fc.params).round(3), "lo": cic[:, 0].round(3), "hi": cic[:, 1].round(3), "p": fc.pvalues.round(4)}); print(cens.to_string(index=False)); cens.to_csv(OUT + 'censoring_model.csv', index=False)
lrc = 2 * (fc.llf - sm.PHReg(y_t, np.zeros((len(y_t), 1)), status=1 - y_e, ties="breslow").fit(disp=0).llf); res["cens_global_LR"] = {"chi2": float(lrc), "df": int(Cm.shape[1]), "p": float(stats.chi2.sf(lrc, Cm.shape[1]))}; print("global LR test of covariates on censoring hazard: chi2=%.1f (df=%d) p=%.1e" % (lrc, Cm.shape[1], res["cens_global_LR"]["p"]))
tt, H0 = fc.baseline_cumulative_hazard[0]; lp = Cm.values @ fc.params
def G_x(i, t): h = H0[np.searchsorted(tt, t, side="right") - 1] if np.searchsorted(tt, t, side="right") > 0 else 0.0; return np.exp(-h * np.exp(lp[i]))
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
json.dump(res, open(OUT + 'results2.json', 'w'), indent=1, default=float); print("done %.0fs" % (time.time() - t0))
