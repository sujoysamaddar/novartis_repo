from lib import *
import statsmodels.api as sm, json
from scipy import stats
OUT = '/home/user/novartis/research/out/'
cov = {"AGEGROUP": "Age group (per SD)", "STAGEBSL": "Stage at baseline", "META": "Metastatic disease", "n_metasites": "Metastatic sites (per SD)", "METALOC4": "Metastasis at masked site 4",
       "RECSTATUS1": "Receptor status 1 positive", "RECSTATUS2": "Receptor status 2 positive", "RECSTATUS3": "Receptor status 3 positive", "has_prior": "Any prior systemic therapy",
       "ecog_ge1": "ECOG ≥ 1 at last visit", "log_dx_to_bsl": "Time since diagnosis, log (per SD)", "log_SAECOUNT": "Serious AE count, log (per SD)", "THERAPY1": "Combination: SERD",
       "THERAPY2": "Combination: NSAI", "THERAPY4": "Combination: chemotherapy", "MENOSTAT": "Postmenopausal"}
Z = XE[[c for c in cov if c in XE]].copy(); Z["MENOSTAT"] = (Z["MENOSTAT"] == 2).astype(float)
prev = {c: round(float(max(Z[c].value_counts(normalize=True).iloc[0], 0)), 3) for c in Z}
print("share of the most common value:", {c: v for c, v in prev.items() if v > .85})
keep = [c for c in Z if prev[c] < 0.95]; dropped = [c for c in Z if c not in keep]; print("dropped near-constant:", dropped)
X = Z[keep].copy()
for c in keep: X[c] = X[c].fillna(X[c].median())
cont = [c for c in ("AGEGROUP", "n_metasites", "log_dx_to_bsl", "log_SAECOUNT") if c in keep]
for c in cont: X[c] = (X[c] - X[c].mean()) / X[c].std()
ph = sm.PHReg(y_t, X.values, status=y_e, ties="breslow").fit(disp=0); ci = np.exp(ph.conf_int())
hr = pd.DataFrame({"covariate": [cov[c] for c in keep], "HR": np.exp(ph.params).round(3), "lo": ci[:, 0].round(3), "hi": ci[:, 1].round(3), "p": ph.pvalues})
# PH check: Schoenfeld-time correlation on retained covariates
sr = ph.schoenfeld_residuals; ev = np.where(y_e == 1)[0]; rk = stats.rankdata(y_t[ev]); hr["PH_rho"] = [round(float(stats.spearmanr(sr[ev, i], rk)[0]), 3) for i in range(len(keep))]
hr["PH_p"] = [float(stats.spearmanr(sr[ev, i], rk)[1]) for i in range(len(keep))]
print(hr.round(4).to_string(index=False))
# time-split HRs (episplit) for retained covariates
def seg(lo, hi):
    k = y_t > lo; T = np.minimum(y_t, hi)[k]; E = np.where(y_t > hi, 0, y_e)[k]
    r = sm.PHReg(T, X.values[k], status=E, entry=np.full(k.sum(), float(lo)), ties="breslow").fit(disp=0); return np.exp(r.params)
for nm, (lo, hi) in {"hr_100_400": (99, 400), "hr_400_900": (400, 900), "hr_900p": (900, 9999)}.items(): hr[nm] = seg(lo, hi).round(2)
print(hr[["covariate", "hr_100_400", "hr_400_900", "hr_900p"]].to_string(index=False))
hr.to_csv(OUT + 'hazard_ratios.csv', index=False); json.dump({"dropped_near_constant": dropped, "prevalence": prev}, open(OUT + 'hr_meta.json', 'w'))
