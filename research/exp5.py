from lib import *
from lib import _rank
import pickle, json, statsmodels.api as sm
from scipy import stats
OUT = '/home/user/novartis/research/out/'; os.makedirs(OUT, exist_ok=True)
R = pickle.load(open('/tmp/claude-0/s/524988996646/scratchpad/exp4.pkl', 'rb'))
core = [c for c in BASE if not c.startswith(("ECG_","QS1_","QS2_","VS_"))]; XC = XE[core]
ENS = ["ridge l2=500 | core", "stumps | core", "ExtraTrees | core", "AFT normal | core"]
new_rep = [sum(_rank(R[n][r]) for n in ENS) / 4 for r in range(4)]; old_rep = [R["PRODUCTION (stumps+ridge | BASE)"][r] for r in range(4)]
new = np.mean([_rank(o) for o in new_rep], 0); old = np.mean([_rank(o) for o in old_rep], 0)
res = {}
res["C_new_rep"] = [round(cindex(y_t, y_e, o), 4) for o in new_rep]; res["C_old_rep"] = [round(cindex(y_t, y_e, o), 4) for o in old_rep]
print("repeat C new", res["C_new_rep"], "old", res["C_old_rep"])
# ---- 1. paired bootstrap of difference
rng = np.random.default_rng(1); dif = []; cn = []; co = []
for _ in range(400):
    i = rng.integers(0, len(y_t), len(y_t)); a = cindex(y_t[i], y_e[i], new[i]); b = cindex(y_t[i], y_e[i], old[i]); cn.append(a); co.append(b); dif.append(a - b)
res["boot"] = {"C_new": [round(cindex(y_t, y_e, new), 4), *np.round(np.percentile(cn, [2.5, 97.5]), 4).tolist()], "C_old": [round(cindex(y_t, y_e, old), 4), *np.round(np.percentile(co, [2.5, 97.5]), 4).tolist()],
  "delta": [round(cindex(y_t, y_e, new) - cindex(y_t, y_e, old), 4), *np.round(np.percentile(dif, [2.5, 97.5]), 4).tolist()], "p_delta_le0": round(float((np.array(dif) <= 0).mean()), 4)}
print("paired bootstrap:", res["boot"])
# ---- 2. Uno's C and time-dependent AUC
def km_cens(t, e):
    ts = np.unique(t); G = []; s = 1.0
    for u in ts: d = ((t == u) & (e == 0)).sum(); n = (t >= u).sum(); s *= 1 - d / n; G.append(s)
    ts = np.array(ts); G = np.array(G)
    return lambda x: np.array([G[(ts <= v).sum() - 1] if (ts <= v).sum() else 1.0 for v in np.atleast_1d(x)])
Gf = km_cens(y_t, y_e)
def uno(t, e, r, tau):
    w = np.where((e == 1) & (t < tau), 1 / np.maximum(Gf(t), 1e-3) ** 2, 0.0); num = den = 0.0
    for i in np.where(w > 0)[0]:
        m = t > t[i]; den += w[i] * m.sum(); num += w[i] * ((r[i] > r[m]).sum() + .5 * (r[i] == r[m]).sum())
    return num / den
res["uno"] = {str(tau): round(uno(y_t, y_e, new, tau), 4) for tau in (730, 1095, 1460, 1825)}
print("Uno C(tau):", res["uno"])
def tdauc(t, e, r, tt):
    case = (t <= tt) & (e == 1); ctrl = t > tt
    wc = 1 / np.maximum(Gf(t[case]), 1e-3); ci = np.where(case)[0]; num = den = 0.0
    for k, i in enumerate(ci): num += wc[k] * ((r[i] > r[ctrl]).sum() + .5 * (r[i] == r[ctrl]).sum()); den += wc[k] * ctrl.sum()
    return num / den
res["auc"] = {str(tt): round(tdauc(y_t, y_e, new, tt), 4) for tt in (365, 730, 1095, 1460)}
print("time-dependent AUC:", res["auc"])
# ---- 3. risk groups: log-rank, HR, 2-yr PFS
q = pd.qcut(pd.Series(new).rank(method="first"), 5, labels=False).values
def kms(t, e, at):
    ks = np.unique(t[e == 1]); s = 1.0; var = 0.0; out = None
    for u in ks:
        if u > at: break
        n = (t >= u).sum(); d = ((t == u) & (e == 1)).sum(); s *= 1 - d / n; var += d / (n * max(n - d, 1))
    return s, s * np.sqrt(var)
tab = []
for k in range(5):
    m = q == k; s, se = kms(y_t[m], y_e[m], 730); s5, se5 = kms(y_t[m], y_e[m], 1460); tab.append({"group": k + 1, "n": int(m.sum()), "events": int(y_e[m].sum()), "pfs_2y": round(s, 3), "se_2y": round(se, 3), "pfs_4y": round(s5, 3), "se_4y": round(se5, 3)})
print(pd.DataFrame(tab).to_string(index=False)); res["quintiles"] = tab
def logrank(t, e, g):
    ks = np.unique(t[e == 1]); G = np.unique(g); O = np.zeros(len(G)); E = np.zeros(len(G)); V = np.zeros((len(G), len(G)))
    for u in ks:
        at = t >= u; n = at.sum(); d = ((t == u) & (e == 1)).sum(); nk = np.array([(at & (g == k)).sum() for k in G]); dk = np.array([((t == u) & (e == 1) & (g == k)).sum() for k in G])
        O += dk; E += d * nk / n
        if n > 1: V += d * (n - d) / (n - 1) * (np.diag(nk / n) - np.outer(nk, nk) / n ** 2)
    x = (O - E)[:-1]; return float(x @ np.linalg.solve(V[:-1, :-1], x)), len(G) - 1
chi, df = logrank(y_t, y_e, q); res["logrank"] = {"chi2": round(chi, 1), "df": df, "p": float(stats.chi2.sf(chi, df))}
ph = sm.PHReg(y_t, (q + 1).astype(float)[:, None], status=y_e, ties="breslow").fit(disp=0)
hr = float(np.exp(ph.params[0])); ci = np.exp(ph.conf_int()[0])
res["trend_hr_per_quintile"] = {"hr": round(hr, 3), "ci": np.round(ci, 3).tolist(), "p": float(ph.pvalues[0])}
m15 = np.isin(q, [0, 4]); p2 = sm.PHReg(y_t[m15], (q[m15] == 4).astype(float)[:, None], status=y_e[m15], ties="breslow").fit(disp=0)
res["hr_Q5_vs_Q1"] = {"hr": round(float(np.exp(p2.params[0])), 2), "ci": np.round(np.exp(p2.conf_int()[0]), 2).tolist()}
print("log-rank:", res["logrank"], "| trend HR/quintile:", res["trend_hr_per_quintile"], "| Q5 vs Q1:", res["hr_Q5_vs_Q1"])
# ---- 4. multivariable Cox with HR, CI, PH check
cov = {"AGEGROUP": "Age group (per bracket)", "STAGEBSL": "Stage at baseline (per step)", "META": "Metastatic disease", "n_metasites": "Number of metastatic sites",
       "METALOC4": "Metastasis at masked site 4", "RECSTATUS1": "Receptor status 1 positive", "RECSTATUS2": "Receptor status 2 positive", "RECSTATUS3": "Receptor status 3 positive",
       "has_prior": "Any prior systemic therapy", "ecog_ge1": "ECOG ≥ 1 at last visit", "log_dx_to_bsl": "Log days since diagnosis", "log_SAECOUNT": "Log serious AE count",
       "THERAPY1": "Combination: SERD", "THERAPY2": "Combination: NSAI", "THERAPY4": "Combination: chemotherapy", "MENOSTAT": "Postmenopausal (vs pre)"}
cv = [c for c in cov if c in XE]; Z = XE[cv].copy()
for c in cv: Z[c] = Z[c].fillna(Z[c].median())
Z["MENOSTAT"] = (Z["MENOSTAT"] == 2).astype(float) if "MENOSTAT" in Z else 0
Zs = Z.copy()
for c in ("AGEGROUP", "STAGEBSL", "n_metasites", "log_dx_to_bsl", "log_SAECOUNT"): Zs[c] = (Z[c] - Z[c].mean()) / Z[c].std() if c in Z else 0
ph = sm.PHReg(y_t, Zs.values, status=y_e, ties="breslow").fit(disp=0)
ci = np.exp(ph.conf_int()); rows = []
for i, c in enumerate(cv): rows.append({"covariate": cov[c], "HR": round(float(np.exp(ph.params[i])), 3), "lo": round(float(ci[i, 0]), 3), "hi": round(float(ci[i, 1]), 3), "p": float(ph.pvalues[i]), "scaled": c in ("AGEGROUP", "STAGEBSL", "n_metasites", "log_dx_to_bsl", "log_SAECOUNT")})
hr_df = pd.DataFrame(rows); print(hr_df.round(4).to_string(index=False)); hr_df.to_csv(OUT + 'hazard_ratios.csv', index=False)
sr = ph.schoenfeld_residuals; ev = np.where(y_e == 1)[0]; rk = stats.rankdata(y_t[ev]); phc = []
for i, c in enumerate(cv):
    r, p = stats.spearmanr(sr[ev, i], rk, nan_policy="omit"); phc.append({"covariate": cov[c], "rho": round(float(r), 3), "p": float(p)})
res["ph_check"] = phc; print("PH assumption (Schoenfeld-time Spearman), p<0.05:", [(d["covariate"], d["rho"], round(d["p"], 4)) for d in phc if d["p"] < .05])
json.dump(res, open(OUT + 'results1.json', 'w'), indent=1)
pickle.dump({"new": new, "old": old, "q": q}, open(OUT + 'oof.pkl', 'wb'))
