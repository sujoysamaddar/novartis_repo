from lib import *
from lib import _rank
from members2 import *
import time, pickle, itertools
t0=time.time()
FOLLOW=("ECG_","QS1_","QS2_","VS_"); PRI=("pmed","rad_","sur_")
FULL=[c for c in BASE if not c.startswith(FOLLOW)]
COUNTS=[c for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT","sae_rate","ctc_rate","ECOG_n") if c in FULL]
ROB=[c for c in FULL if c not in COUNTS]
def shift(Xb,Xtr_,seed):
    rg=np.random.default_rng(seed); X=Xb.copy()
    for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT"):
        if c in X: X[c]=X[c]+rg.poisson(max(float(np.nanmean(Xtr_[c])),0.5),len(X))
    for c in [c for c in X.columns if c.endswith("_n")]: X[c]=np.nanquantile(Xtr_[c].values,0.9)
    return X
MEM={"ridge":lambda a,t,e,b:m_lin(a,t,e,b),"stumps":lambda a,t,e,b:m_cox(a,t,e,b,seeds=(0,1,2)),"et":lambda a,t,e,b:m_et(a,t,e,b,seeds=(0,)),"aft":lambda a,t,e,b:m_aft(a,t,e,b,seeds=(0,)),
     "pair":m_pair,"hor":m_hor,"horx":m_horx,"cat":m_cat}
R={}
for k,fn in MEM.items():
    clean=[];shf=[]
    for rep in range(3):
        o=np.zeros(len(XE)); os_=np.zeros(len(XE))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=100+rep).split(XE,y_e):
            Xa,Xb=XE.iloc[a][ROB],XE.iloc[b][ROB]; o[b]=fn(Xa,y_t[a],y_e[a],Xb); os_[b]=fn(Xa,y_t[a],y_e[a],shift(Xb,XE.iloc[a][ROB],rep*100+b[0]))
        clean.append(o); shf.append(os_)
    R[k]=(clean,shf); c=[cindex(y_t,y_e,o) for o in clean]; s=[cindex(y_t,y_e,o) for o in shf]
    print(f"{k:7s} clean {np.mean(c):.4f} ± {np.std(c):.4f} | shifted {np.mean(s):.4f} | ({time.time()-t0:.0f}s)",flush=True)
pickle.dump(R,open('out/members_oof.pkl','wb'))
def ens(names,which):
    return [np.mean([_rank(R[n][which][r]) for n in names],0) for r in range(3)]
base=["ridge","stumps","et","aft"]
print("--- ensembles (mean over 3 repeats): clean | shifted")
res=[]
for k in range(2,9):
    for combo in itertools.combinations(MEM,k):
        c=np.mean([cindex(y_t,y_e,o) for o in ens(combo,0)]); s=np.mean([cindex(y_t,y_e,o) for o in ens(combo,1)]); res.append((c,s,combo))
print("baseline 4-model:",[ (round(np.mean([cindex(y_t,y_e,o) for o in ens(base,w)]),4)) for w in (0,1)])
for c,s,combo in sorted(res,reverse=True)[:12]: print(f"{c:.4f} | {s:.4f}  {'+'.join(combo)}")
print("all 8:",[round(np.mean([cindex(y_t,y_e,o) for o in ens(list(MEM),w)]),4) for w in (0,1)])
