from lib import *
from lib import _rank
import json
OUT = '/home/user/novartis/research/out/'
core = [c for c in BASE if not c.startswith(("ECG_","QS1_","QS2_","VS_"))]; prior = [c for c in core if c.startswith(("pmed","rad_","sur_"))]
noprior = [c for c in core if c not in prior]
def v2(Xa, ta, ea, Xb): return np.mean([m_lin(Xa, ta, ea, Xb, l2=500.0), m_cox(Xa, ta, ea, Xb, seeds=(0,1,2)), m_et(Xa, ta, ea, Xb, seeds=(0,)), m_aft(Xa, ta, ea, Xb, seeds=(0,))], 0)
def v1(Xa, ta, ea, Xb): return (m_cox(Xa, ta, ea, Xb, seeds=(0,1,2)) + m_lin(Xa, ta, ea, Xb, l2=500.0)) / 2
hp = (XE.pmed_n > 0).values; rows = []
for tr_name, trm in (("pretreated", hp), ("treatment-naive", ~hp)):
    te_name = "treatment-naive" if tr_name == "pretreated" else "pretreated"; tem = ~trm
    for mname, fn, cols in (("v1: stumps+ridge, all follow-up feats", v1, BASE), ("v2 ensemble, tab+ECOG+prior", v2, core), ("v2 ensemble, tab+ECOG (no prior-therapy)", v2, noprior)):
        A = XE.loc[trm, cols]; B = XE.loc[tem, cols]; p = fn(A, y_t[trm], y_e[trm], B); c = cindex(y_t[tem], y_e[tem], p)
        # within-domain reference via 5-fold CV on the target domain
        o = np.zeros(tem.sum()); Xt = XE.loc[tem, cols]; tt, ee = y_t[tem], y_e[tem]
        for a, b in StratifiedKFold(5, shuffle=True, random_state=1).split(Xt, ee): o[b] = fn(Xt.iloc[a], tt[a], ee[a], Xt.iloc[b])
        rows.append({"train": tr_name, "test": te_name, "model": mname, "C_transfer": round(c, 4), "C_within_target": round(cindex(tt, ee, o), 4)})
        print(rows[-1], flush=True)
df = pd.DataFrame(rows); df["gap"] = (df.C_transfer - df.C_within_target).round(4); df.to_csv(OUT + 'shift_test.csv', index=False); print(df.to_string(index=False))
