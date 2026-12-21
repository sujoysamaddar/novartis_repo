from lib import *
import pickle, itertools
R = pickle.load(open('/tmp/claude-0/s/524988996646/scratchpad/exp1.pkl', 'rb'))
def run(name, model, X, **kw):
    oo = cv_oof(model, X, **kw); R[name] = oo; c = cs(oo); print(f"{name:34s} C={c.mean():.4f} ± {c.std():.4f}", flush=True)
run("ExtraTrees-mart | base", m_et, XE[BASE]); run("ExtraTrees-mart | base+eng", m_et, XE)
for l2 in (100, 300, 1000, 3000): run(f"ridge-cox l2={l2} | base", m_lin, XE[BASE], l2=float(l2))
core = [c for c in BASE if not c.startswith(("ECG_", "QS1_", "QS2_", "VS_"))]
run("ridge-cox | tab+ECOG+prior", m_lin, XE[core], l2=500.0)
run("cox-stumps | tab+ECOG+prior", m_cox, XE[core])
# ensembles: rank-average OOF of the same repeat
def ens(names, w=None):
    w = w or [1] * len(names); return [sum(wi * _rank(R[n][r]) for wi, n in zip(w, names)) / sum(w) for r in range(len(R[names[0]]))]
cands = {"cox-stumps | base": "cox", "ridge-cox l2=1000 | base": "lin", "ExtraTrees-mart | base": "et", "AFT normal | base+eng": "aft"}
print("--- ensembles")
for k in (2, 3, 4):
    for combo in itertools.combinations(cands, k):
        c = cs(ens(list(combo))); print(f"{'+'.join(cands[n] for n in combo):22s} C={c.mean():.4f} ± {c.std():.4f}")
pickle.dump(R, open('/tmp/claude-0/s/524988996646/scratchpad/exp2.pkl', 'wb'))
