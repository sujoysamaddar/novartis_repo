from lib import *
from lib import _rank
import pickle, itertools
core = [c for c in BASE if not c.startswith(("ECG_","QS1_","QS2_","VS_"))]
XC = XE[core]; XCE = XE[core + [c for c in ENG if c in XE and not c.startswith(("has_ECG","has_QS","has_VS","bmi","weight","qol"))]]
R = {}
def run(name, model, X, **kw):
    oo = cv_oof(model, X, reps=4, seed0=200, **kw); R[name] = oo; c = cs(oo); print(f"{name:34s} C={c.mean():.4f} ± {c.std():.4f}", flush=True)
def prod(Xa, ta, ea, Xb): return (m_cox(Xa, ta, ea, Xb, seeds=(0,1,2)) + m_lin(Xa, ta, ea, Xb, l2=500.0)) / 2
run("PRODUCTION (stumps+ridge | BASE)", prod, XE[BASE])
run("ridge l2=500 | core", m_lin, XC, l2=500.0)
run("ridge l2=200 | core", m_lin, XC, l2=200.0)
run("stumps | core", m_cox, XC, seeds=(0,1,2))
run("stumps depth2 | core", m_cox, XC, depth=2, n=300)
run("ExtraTrees | core", m_et, XC)
run("AFT normal | core", m_aft, XC)
run("ridge | core+eng", m_lin, XCE, l2=500.0)
run("stumps | core+eng", m_cox, XCE, seeds=(0,1,2))
run("ExtraTrees | core+eng", m_et, XCE)
def ens(names, w=None):
    w = w or [1]*len(names); return [sum(wi*_rank(R[n][r]) for wi, n in zip(w, names))/sum(w) for r in range(len(R[names[0]]))]
print("--- ensembles on core")
base = ["ridge l2=500 | core", "stumps | core", "ExtraTrees | core", "AFT normal | core", "ridge | core+eng", "stumps | core+eng", "ExtraTrees | core+eng"]
best = []
for k in (2, 3, 4):
    for combo in itertools.combinations(base, k):
        c = cs(ens(list(combo))); best.append((c.mean(), c.std(), combo))
for m, s, combo in sorted(best, reverse=True)[:8]: print(f"C={m:.4f} ± {s:.4f}  {' + '.join(combo)}")
pickle.dump(R, open('/tmp/claude-0/s/524988996646/scratchpad/exp4.pkl', 'wb'))
