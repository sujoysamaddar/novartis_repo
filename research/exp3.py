from lib import *
from lib import _rank
import pickle, itertools
G = {"tab": [c for c in BASE if not c.startswith(("ECOG_","VS_","ECG_","QS1_","QS2_","pmed","rad_","sur_"))],
     "ECOG": [c for c in BASE if c.startswith("ECOG_")], "prior": [c for c in BASE if c.startswith(("pmed","rad_","sur_"))],
     "VS": [c for c in BASE if c.startswith("VS_")], "ECG": [c for c in BASE if c.startswith("ECG_")], "QoL": [c for c in BASE if c.startswith(("QS1_","QS2_"))]}
print({k: len(v) for k, v in G.items()})
print("--- ridge-cox(l2=500) over all 2^6-1 group subsets (3x5 CV, seeds 100-102), sorted")
res = []
for r in range(1, 7):
    for combo in itertools.combinations(G, r):
        cols = sum((G[g] for g in combo), []); c = cs(cv_oof(m_lin, XE[cols], l2=500.0)); res.append((c.mean(), c.std(), "+".join(combo), len(cols)))
for m, s, n, k in sorted(res, reverse=True)[:12]: print(f"{n:28s} k={k:3d} C={m:.4f} ± {s:.4f}")
print("full set:", [f"{m:.4f}" for m, s, n, k in res if n == "tab+ECOG+prior+VS+ECG+QoL"])
# ---- nested CV: choose group subset on inner folds, evaluate on outer fold (unbiased estimate of 'select then fit')
subsets = [sum((G[g] for g in combo), []) for r in range(1, 7) for combo in itertools.combinations(G, r)]
names = ["+".join(combo) for r in range(1, 7) for combo in itertools.combinations(G, r)]
def inner_pick(Xa, ta, ea):
    best, bi = -1, 0
    for i, cols in enumerate(subsets):
        sc = []
        for a, b in StratifiedKFold(4, shuffle=True, random_state=7).split(Xa, ea):
            p = m_lin(Xa.iloc[a][cols], ta[a], ea[a], Xa.iloc[b][cols], l2=500.0); sc.append(cindex(ta[b], ea[b], p))
        if np.mean(sc) > best: best, bi = np.mean(sc), i
    return bi
nest = []; picks = []
for rep in range(2):
    o = np.zeros(len(XE))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=500 + rep).split(XE, y_e):
        Xa = XE.iloc[a]; bi = inner_pick(Xa, y_t[a], y_e[a]); picks.append(names[bi])
        o[b] = m_lin(Xa[subsets[bi]], y_t[a], y_e[a], XE.iloc[b][subsets[bi]], l2=500.0)
    nest.append(cindex(y_t, y_e, o))
print("NESTED (select subset by inner CV, evaluate outer):", np.round(nest, 4), "mean %.4f" % np.mean(nest)); print("picked:", pd.Series(picks).value_counts().to_dict())
