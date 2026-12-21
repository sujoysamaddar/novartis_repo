from lib import *
import time, pickle
print("features: base", len(BASE), "| engineered +", len(ENG), "| all", X0.shape[1]); R = {}
def run(name, model, X, **kw):
    t0 = time.time(); oo = cv_oof(model, X, **kw); R[name] = oo; c = cs(oo)
    print(f"{name:34s} C={c.mean():.4f} ± {c.std():.4f}  ({time.time()-t0:.0f}s)", flush=True)
run("cox-stumps | base",        m_cox, XE[BASE])
run("cox-stumps | base+eng",    m_cox, XE)
run("cox-stumps | all feats",   m_cox, engineer(X0))
run("cox depth2 | base+eng",    m_cox, XE, depth=2, n=400)
run("ridge-cox  | base",        m_lin, XE[BASE])
run("ridge-cox  | base+eng",    m_lin, XE)
run("AFT normal | base+eng",    m_aft, XE)
run("AFT logistic| base+eng",   m_aft, XE, dist="logistic")
run("ExtraTrees-mart | base+eng", m_et, XE)
pickle.dump(R, open('/tmp/claude-0/s/524988996646/scratchpad/exp1.pkl', 'wb'))
