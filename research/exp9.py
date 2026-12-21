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
def boot_c(mask, o, B=300, seed=0):
    idx = np.where(mask)[0]; rng = np.random.default_rng(seed); cs_ = [cindex(y_t[i], y_e[i], o[i]) for i in (rng.choice(idx, len(idx)) for _ in range(B))]
    return cindex(y_t[idx], y_e[idx], o[idx]), *np.percentile(cs_, [2.5, 97.5])
# ---------- 2. fully nested CV (feature set x model family chosen by inner CV)
cands = {f"{fs}|{mn}": (cols, fn) for fs, cols in (("ALL", BASE), ("FULL", FULL), ("HEDGE", HEDGE)) for mn, fn in (("ridge", lambda a, t, e, b: m_lin(a, t, e, b)), ("stumps", lambda a, t, e, b: m_cox(a, t, e, b, seeds=(0,))), ("ridge+stumps", fast))}
def inner(Xa, ta, ea):
    best, bk = -1, None
    for k, (cols, fn) in cands.items():
        sc = [cindex(ta[b], ea[b], fn(Xa.iloc[a][cols], ta[a], ea[a], Xa.iloc[b][cols])) for a, b in StratifiedKFold(4, shuffle=True, random_state=3).split(Xa, ea)]
        if np.mean(sc) > best: best, bk = np.mean(sc), k
    return bk
nest, picks, nonnest = [], [], {k: [] for k in cands}
for rep in range(2):
    o = np.zeros(len(XE)); ok = {k: np.zeros(len(XE)) for k in cands}
    for a, b in StratifiedKFold(5, shuffle=True, random_state=700 + rep).split(XE, y_e):
        Xa = XE.iloc[a]; k = inner(Xa, y_t[a], y_e[a]); picks.append(k); cols, fn = cands[k]; o[b] = fn(Xa[cols], y_t[a], y_e[a], XE.iloc[b][cols])
        for kk, (cc, ff) in cands.items(): ok[kk][b] = ff(Xa[cc], y_t[a], y_e[a], XE.iloc[b][cc])
    nest.append(cindex(y_t, y_e, o))
    for kk in cands: nonnest[kk].append(cindex(y_t, y_e, ok[kk]))
best_nn = max(nonnest, key=lambda k: np.mean(nonnest[k])); res["nested"] = {"nested_C": [round(x, 4) for x in nest], "nested_mean": float(np.mean(nest)), "best_fixed": best_nn, "best_fixed_mean": float(np.mean(nonnest[best_nn])), "optimism": float(np.mean(nonnest[best_nn]) - np.mean(nest)), "picks": pd.Series(picks).value_counts().to_dict(), "all_fixed": {k: float(np.mean(v)) for k, v in nonnest.items()}}
print("2 NESTED:", res["nested"], "(%.0fs)" % (time.time() - t0), flush=True)
# ---------- 6. eligibility-style pseudo-trial subgroup (treatment-naive for advanced disease, ECOG<=1, postmenopausal)
elig = ((XE.pmed_n == 0) & (XE.ECOG_ECOG_last.fillna(0) <= 1) & (XE.MENOSTAT == 2)).values
ohedge = np.mean([_rank(o) for o in cv_oof(ens, XE[HEDGE], reps=3, seed0=100)], 0); rows = []
for nm, m in (("trial-like (no prior systemic, ECOG<=1, postmenopausal)", elig), ("all others", ~elig)):
    for mn, o in (("v2 full", oe), ("v2 hedge", ohedge)):
        c, lo, hi = boot_c(m, o); rows.append({"group": nm, "model": mn, "n": int(m.sum()), "events": int(y_e[m].sum()), "C": c, "lo": lo, "hi": hi})
el = pd.DataFrame(rows); print("6 PSEUDO-TRIAL:\n", el.round(3).to_string(index=False)); el.to_csv(OUT + 'pseudo_trial.csv', index=False)
# ---------- 7. informative missingness
mis = pd.DataFrame({f"has_{n}": (XE[f"{n}_n"].fillna(0) > 0).astype(float) for n in ("VS", "ECOG", "ECG", "QS1", "QS2") if f"{n}_n" in XE}); mis["has_prior"] = (XE.pmed_n > 0).astype(float); mis["has_rad"] = (XE.rad_n > 0).astype(float); mis["has_sur"] = (XE.sur_n > 0).astype(float)
mrow = []
for c in mis:
    m = mis[c].values.astype(bool)
    if m.sum() < 30 or (~m).sum() < 30: continue
    ph = sm.PHReg(y_t, mis[[c]].values.astype(float), status=y_e, ties="breslow").fit(disp=0); mrow.append({"indicator": c, "share_present": float(m.mean()), "HR": float(np.exp(ph.params[0])), "lo": float(np.exp(ph.conf_int()[0, 0])), "hi": float(np.exp(ph.conf_int()[0, 1])), "p": float(ph.pvalues[0])})
mi = pd.DataFrame(mrow); print("7 MISSINGNESS INDICATORS (univariate Cox):\n", mi.round(3).to_string(index=False)); mi.to_csv(OUT + 'missingness.csv', index=False)
cm = cs(cv_oof(lambda a, t, e, b: m_lin(a, t, e, b, l2=10.0), mis, reps=3, seed0=100)); print("   C using ONLY missingness indicators: %.4f" % cm.mean()); res["miss_only_C"] = float(cm.mean())
# ---------- 14. observation frequency
nf = [c for c in ("VS_n", "ECOG_n", "ECG_n", "QS1_n", "QS2_n") if c in XE]; res["count_only_C"] = float(cs(cv_oof(lambda a, t, e, b: m_lin(a, t, e, b, l2=10.0), XE[nf], reps=3, seed0=100)).mean())
cnt_in_full = [c for c in FULL if c.endswith("_n")]; no_cnt = [c for c in FULL if c not in cnt_in_full]
a1 = cs(cv_oof(fast, XE[FULL], reps=3, seed0=100)).mean(); a2 = cs(cv_oof(fast, XE[no_cnt], reps=3, seed0=100)).mean(); res["obs_freq"] = {"count_cols_in_full": cnt_in_full, "C_full": float(a1), "C_without_counts": float(a2), "C_counts_only": res["count_only_C"]}
print("14 OBSERVATION FREQUENCY: counts-only C %.4f | full %.4f | full without %s: %.4f" % (res["count_only_C"], a1, cnt_in_full, a2), flush=True)
# ---------- 12. subgroup equity + interactions
rows = []
for nm, col, lab_ in (("Age group", "AGEGROUP", {1: "<50", 2: "50-59", 3: "60-69", 4: "70-79", 5: ">=80"}), ("Ethnicity", "ETHNIC", {1: "Caucasian", 2: "Black", 3: "Asian", 97: "Unknown", 98: "Other"}), ("Menopausal", "MENOSTAT", {1: "Pre/peri", 2: "Post"}), ("ECOG last", None, None)):
    if nm == "ECOG last": groups = {"ECOG 0": (XE.ECOG_ECOG_last == 0).values, "ECOG >=1": (XE.ECOG_ECOG_last >= 1).values, "ECOG missing": XE.ECOG_ECOG_last.isna().values}
    else: groups = {lab_[v]: (XE[col] == v).values for v in lab_ if (XE[col] == v).sum() > 0}
    for g, m in groups.items():
        if m.sum() >= 25 and y_e[m].sum() >= 10: c, lo, hi = boot_c(m, oe, B=200); rows.append({"factor": nm, "group": g, "n": int(m.sum()), "events": int(y_e[m].sum()), "C": c, "lo": lo, "hi": hi})
sg = pd.DataFrame(rows); print("12 SUBGROUP C (OOF, bootstrap 95% CI):\n", sg.round(3).to_string(index=False)); sg.to_csv(OUT + 'subgroups_equity.csv', index=False)
B_ = pd.DataFrame({"age": XE.AGEGROUP, "ecog": (XE.ECOG_ECOG_last >= 1).astype(float), "prior": (XE.pmed_n > 0).astype(float), "site4": XE.METALOC4, "dx": np.log1p((-XE.STAGEINITDAY).clip(lower=0))}).fillna(0); B_ = (B_ - B_.mean()) / B_.std()
f0 = sm.PHReg(y_t, B_.values, status=y_e, ties="breslow").fit(disp=0); inter = []
for a_, b_ in (("age", "prior"), ("ecog", "prior"), ("site4", "prior"), ("age", "ecog"), ("site4", "ecog"), ("age", "site4")):
    X2 = np.column_stack([B_.values, B_[a_] * B_[b_]]); f2 = sm.PHReg(y_t, X2, status=y_e, ties="breslow").fit(disp=0); lr = 2 * (f2.llf - f0.llf)
    inter.append({"interaction": f"{a_} x {b_}", "HR_interaction": float(np.exp(f2.params[-1])), "LR_chi2": float(lr), "p": float(stats.chi2.sf(lr, 1))})
it = pd.DataFrame(inter); print("12b INTERACTIONS (LR test, 1 df; 6 tests -> Bonferroni 0.0083):\n", it.round(4).to_string(index=False)); it.to_csv(OUT + 'interactions.csv', index=False)
print("  (%.0fs)" % (time.time() - t0), flush=True)
# ---------- 13. stability: bootstrap feature-group removal + stumps top-10 inclusion
G = {"tab": [c for c in BASE if not c.startswith(("ECOG_", "VS_", "ECG_", "QS1_", "QS2_") + PRI)], "ECOG": [c for c in BASE if c.startswith("ECOG_")], "prior": [c for c in BASE if c.startswith(PRI)], "VS": [c for c in BASE if c.startswith("VS_")], "ECG": [c for c in BASE if c.startswith("ECG_")], "QoL": [c for c in BASE if c.startswith(("QS1_", "QS2_"))]}
allc = sum(G.values(), []); rng = np.random.default_rng(3); gain = {k: [] for k in G}; incl = pd.Series(0, index=FULL); nb = 40
for b_ in range(nb):
    ib = rng.integers(0, len(y_t), len(y_t)); oob = np.setdiff1d(np.arange(len(y_t)), ib)
    base_c = cindex(y_t[oob], y_e[oob], m_lin(XE.iloc[ib][allc], y_t[ib], y_e[ib], XE.iloc[oob][allc]))
    for k, v in G.items(): gain[k].append(cindex(y_t[oob], y_e[oob], m_lin(XE.iloc[ib][[c for c in allc if c not in set(v)]], y_t[ib], y_e[ib], XE.iloc[oob][[c for c in allc if c not in set(v)]])) - base_c)
    P = dict(max_depth=1, eta=0.02, subsample=0.7, colsample_bytree=0.5, min_child_weight=10, reg_lambda=10, objective="survival:cox", nthread=4)
    m = xgb.train(P, xgb.DMatrix(XE.iloc[ib][FULL], label=lab(y_t[ib], y_e[ib])), 500); g_ = pd.Series(m.get_score(importance_type="gain")).sort_values(ascending=False).head(10).index; incl[g_] += 1
st = pd.DataFrame([{"group": k, "mean_change_when_removed": float(np.mean(v)), "share_boot_removal_helps": float(np.mean(np.array(v) > 0)), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))} for k, v in gain.items()]); print("13 STABILITY (40 bootstraps, OOB C):\n", st.round(4).to_string(index=False)); st.to_csv(OUT + 'stability_groups.csv', index=False)
inc = (incl / nb).sort_values(ascending=False).head(12); print("   top-10-gain inclusion frequency:\n", inc.round(2).to_string()); inc.rename("freq").to_csv(OUT + 'stability_features.csv')
print("  (%.0fs)" % (time.time() - t0), flush=True)
# ---------- 15. learning curve
lc = []
for frac in (0.2, 0.35, 0.5, 0.7, 0.85, 1.0):
    cs_ = []
    for rep in range(3):
        o = np.zeros(len(XE)); r2 = np.random.default_rng(rep)
        for a, b in StratifiedKFold(5, shuffle=True, random_state=900 + rep).split(XE, y_e):
            a2 = r2.choice(a, int(len(a) * frac), replace=False); o[b] = fast(XE.iloc[a2][FULL], y_t[a2], y_e[a2], XE.iloc[b][FULL])
        cs_.append(cindex(y_t, y_e, o))
    lc.append({"train_n": int(0.8 * len(XE) * frac), "C": float(np.mean(cs_)), "sd": float(np.std(cs_))})
lcd = pd.DataFrame(lc); print("15 LEARNING CURVE:\n", lcd.round(4).to_string(index=False)); lcd.to_csv(OUT + 'learning_curve.csv', index=False)
# ---------- 10. time-varying: horizon-specific models; RMST by quintile
def trunc_c(t, e, r, tau):
    num = den = 0.0
    for i in np.where((e == 1) & (t < tau))[0]: m = t > t[i]; den += m.sum(); num += (r[i] > r[m]).sum() + .5 * (r[i] == r[m]).sum()
    return num / den
rows = []; tau_e = 700
oe_glob = np.zeros(len(XE)); oe_early = np.zeros(len(XE)); ol_glob = np.full(len(XE), np.nan); ol_late = np.full(len(XE), np.nan); lm = y_t > 700
for a, b in StratifiedKFold(5, shuffle=True, random_state=100).split(XE, y_e):
    Xa, Xb = XE.iloc[a][FULL], XE.iloc[b][FULL]; oe_glob[b] = fast(Xa, y_t[a], y_e[a], Xb)
    te, ee = np.minimum(y_t[a], tau_e), np.where(y_t[a] > tau_e, 0, y_e[a]); oe_early[b] = fast(Xa, te, ee, Xb)
    al = a[lm[a]]; bl = b[lm[b]]; tl, el_ = y_t[al] - 700, y_e[al]; ol_late[bl] = fast(XE.iloc[al][FULL], tl, el_, XE.iloc[bl][FULL]); ol_glob[bl] = oe_glob[bl]
tv = {"early_C_global": trunc_c(y_t, y_e, oe_glob, tau_e), "early_C_early_model": trunc_c(y_t, y_e, oe_early, tau_e)}
ml_ = lm; tv["late_C_global"] = cindex(y_t[ml_] - 700, y_e[ml_], oe_glob[ml_]); tv["late_C_late_model"] = cindex(y_t[ml_] - 700, y_e[ml_], ol_late[ml_]); res["time_varying"] = tv
print("10 HORIZON-SPECIFIC MODELS:", {k: round(v, 4) for k, v in tv.items()})
q = pd.qcut(pd.Series(oe).rank(method="first"), 5, labels=False).values; tau = 1460; grid = np.arange(0, tau + 1, 5); rm = []
for k in range(5):
    m = q == k; tt = y_t[m]; ee = y_e[m]; s = 1.0; S = []; ks = np.unique(tt[ee == 1])
    for g in grid:
        s_ = 1.0
        for u in ks:
            if u > g: break
            n = (tt >= u).sum(); d = ((tt == u) & (ee == 1)).sum(); s_ *= 1 - d / n
        S.append(s_ if g >= 100 else 1.0)
    rm.append({"quintile": k + 1, "RMST_4y_days": float(np.trapz(S, grid))})
rmd = pd.DataFrame(rm); print("   RMST to 4 years by quintile (days):", rmd.RMST_4y_days.round(0).tolist()); rmd.to_csv(OUT + 'rmst.csv', index=False)
# ---------- 11. calibration + decision curve (2-year), OOF score
z = (oe - oe.mean()) / oe.std(); ph = sm.PHReg(y_t, z[:, None], status=y_e, ties="breslow").fit(disp=0)
tt_, H0 = ph.baseline_cumulative_hazard[0]; H2 = H0[np.searchsorted(tt_, 730, side="right") - 1]; pred2 = 1 - np.exp(-H2 * np.exp(ph.params[0] * z))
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
            zc = (oc - oc.mean()) / oc.std(); pc = sm.PHReg(y_t, zc[:, None], status=y_e, ties="breslow").fit(disp=0); t2, H02 = pc.baseline_cumulative_hazard[0]; sc = 1 - np.exp(-H02[np.searchsorted(t2, 730, side="right") - 1] * np.exp(pc.params[0] * zc))
        hi = sc >= pt
        if hi.sum() < 20: row[nm] = np.nan; continue
        r_, _ = km_at(y_t[hi], y_e[hi], 730); row[nm] = hi.mean() * (r_ - (1 - r_) * pt / (1 - pt))
    rows.append(row)
dc = pd.DataFrame(rows); print("11b DECISION CURVE (net benefit, 2y):\n", dc.round(4).to_string(index=False)); dc.to_csv(OUT + 'decision_curve.csv', index=False)
res["calib_slope"] = float(ph.params[0]); json.dump(res, open(OUT + 'results3.json', 'w'), indent=1, default=float); print("done %.0fs" % (time.time() - t0))
