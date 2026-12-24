from lib import *
from lib import _rank
from members2 import *
import pickle, time
t0=time.time()
exec(open('exp16.py').read().split("MEM={")[0].split("t0=time.time()")[1])     # reuse feature-set definitions
CLIN=[c for c in S1 if c.startswith(('AGE','MENO','STAGE','META','LOC','RECSTATUS','HIST','THERAPY','dx_to','ECOG_','pm','rad_since','sur_since'))]
MEM={"ridge":(lambda a,t,e,b:m_lin(a,t,e,b),S1),"stumps":(lambda a,t,e,b:m_cox(a,t,e,b,seeds=(0,1,2)),S1),"et":(lambda a,t,e,b:m_et(a,t,e,b,seeds=(0,)),S1),"aft":(lambda a,t,e,b:m_aft(a,t,e,b,seeds=(0,)),S1),
     "pair":(m_pair,S1),"horx":(m_horx,S1),"dq":(lambda a,t,e,b:m_lin_dq(a,t,e,b),S1),"clin":(lambda a,t,e,b:m_cox(a,t,e,b,seeds=(0,1,2)),CLIN)}
def level_shift(Xb,Xa,seed):
    """Affine level shift of every other continuous feature, as when another study measures on a different scale/offset."""
    X=Xb.copy().astype(float); cont=[c for c in X.columns if Xa[c].nunique()>10]; rg=np.random.default_rng(seed)
    for c in [c for k,c in enumerate(cont) if k%2==0]:
        m,s=Xa[c].mean(),Xa[c].std()
        X[c]=m+1.25*(X[c]-m)+rg.choice([-1,1])*0.4*s
    return X
SH={}
for k,(fn,cols) in MEM.items():
    o3=[]
    for rep in range(3):
        o=np.zeros(len(XX))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=100+rep).split(XX,y_e):
            o[b]=fn(XX.iloc[a][cols],y_t[a],y_e[a],level_shift(XX.iloc[b][cols],XX.iloc[a][cols],rep*100+b[0]))
        o3.append(o)
    SH[k]=o3; print(f"{k:7s} C under level shift = {np.mean([cindex(y_t,y_e,o) for o in o3]):.4f} ({time.time()-t0:.0f}s)",flush=True)
R=pickle.load(open('out/exp16.pkl','rb'))
def blend(Rd,wts): return [sum(w*_rank(Rd[n][r]) for n,w in wts.items())/sum(wts.values()) for r in range(3)]
base={"ridge":1,"stumps":1,"et":1,"aft":1}
cfgs={"v3 base (4 models)":base,"base + dq":{**base,"dq":1},"diverse 0.7/0.3":{**{k:0.7/4 for k in base},"pair":.075,"horx":.075,"dq":.075,"clin":.075},"diverse 0.5/0.5":{**{k:0.5/4 for k in base},"pair":.125,"horx":.125,"dq":.125,"clin":.125},
      "dq-heavy: base + 2x dq":{**base,"dq":2}}
print("\\n--- blends: clean | under level shift | loss")
for nm,w in cfgs.items():
    c=np.mean([cindex(y_t,y_e,o) for o in blend(R,w)]); s=np.mean([cindex(y_t,y_e,o) for o in blend(SH,w)]); print(f"{nm:26s} {c:.4f} | {s:.4f} | {c-s:+.4f}")
