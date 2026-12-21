from lib import *
import statsmodels.api as sm
cols = ["AGEGROUP","STAGEBSL","METALOC4","has_prior","ecog_ge1","RECSTATUS2","RECSTATUS3","n_metasites"]
Z = XE[cols].copy()
for c in cols: Z[c] = Z[c].fillna(Z[c].median())
Z = (Z - Z.mean()) / Z.std()
print("events by time:", {k: int(((y_t >= a) & (y_t < b) & (y_e == 1)).sum()) for k, (a, b) in {"100-300": (100, 300), "300-600": (300, 600), "600-1000": (600, 1000), "1000+": (1000, 9999)}.items()})
def hr(lo, hi):
    keep = y_t > lo; T = np.minimum(y_t, hi)[keep]; E = np.where(y_t > hi, 0, y_e)[keep]    # episplit: only follow patients alive at `lo`, cut at `hi`
    r = sm.PHReg(T, Z.values[keep], status=E, entry=np.full(keep.sum(), float(lo)), ties="breslow").fit(disp=0)
    return np.exp(r.params), r.pvalues
rows = {}
for name, (lo, hi) in {"100-400d": (99, 400), "400-900d": (400, 900), ">900d": (900, 9999)}.items(): rows[name] = hr(lo, hi)[0]
print(pd.DataFrame(rows, index=cols).round(2).to_string())
print("\nHR per SD; PH holds if columns are similar")
