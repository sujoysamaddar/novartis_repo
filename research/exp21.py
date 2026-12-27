from lib import *
from lib import _rank
import pickle
from scipy import stats
R=pickle.load(open('out/exp16.pkl','rb'))
base=np.mean([_rank(R[k][0]) for k in("ridge","stumps","et","aft")],0); ext=np.mean([_rank(R[k][0]) for k in("pair","horx","dq","clin")],0); oof=0.7*base+0.3*ext
print("OOF C: %.4f"%cindex(y_t,y_e,oof))
cens=(y_e==0); tc=y_t[cens]
print("censoring-time quantiles (days):",np.percentile(tc,[5,10,25,50,75,90]).round(0).tolist(),"| share censored before 730 d: %.2f, before 365 d: %.2f"%((tc<730).mean(),(tc<365).mean()))
pr=pd.Series(oof).rank(pct=True).values
for lo,hi in ((100,365),(365,730),(730,1460),(1460,9999)):
    m=cens&(y_t>=lo)&(y_t<hi); print(f"  censored in [{lo},{hi}) d: n={m.sum():3d} mean predicted-risk percentile {pr[m].mean():.3f}")
rho,p=stats.spearmanr(pr[cens],y_t[cens]); print("Spearman(predicted risk, censoring time) among censored: rho=%.3f p=%.4f"%(rho,p))
# death-as-event sensitivity: relabel a share p of patients censored before X days as events (competing deaths), re-evaluate the SAME out-of-fold predictions
rng=np.random.default_rng(0)
for X in (730,):
    for p_ in (0,0.25,0.5,1.0):
        cs_=[]
        for _ in range(30 if 0<p_<1 else 1):
            e2=y_e.copy(); idx=np.where(cens&(y_t<X))[0]; flip=idx[rng.random(len(idx))<p_]; e2[flip]=1; cs_.append(cindex(y_t,e2,oof))
        print(f"  {int(p_*100):3d}% of the {int((cens&(y_t<X)).sum())} patients censored before {X} d treated as events: C={np.mean(cs_):.4f}")
