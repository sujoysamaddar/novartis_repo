from lib import *
from lib import _rank
from scipy.optimize import curve_fit
import time
t0=time.time()
FOLLOW=("ECG_","QS1_","QS2_","VS_"); FULL=[c for c in BASE if not c.startswith(FOLLOW)]
COUNTS=[c for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT","sae_rate","ctc_rate","ECOG_n") if c in FULL]; ROB=[c for c in FULL if c not in COUNTS]
EX=pd.read_csv('out/prior_extra_train.csv',index_col=0); EX.index=XE.index; XX=pd.concat([XE,EX],axis=1); S1=ROB+list(EX.columns)
q=np.searchsorted(np.quantile(y_t,[.25,.5,.75]),y_t,side="right"); SL=y_e*4+q
def ens(Xa,ta,ea,Xb): return np.mean([m_lin(Xa,ta,ea,Xb),m_cox(Xa,ta,ea,Xb,seeds=(0,)),m_et(Xa,ta,ea,Xb,seeds=(0,)),m_aft(Xa,ta,ea,Xb,seeds=(0,))],0)
fr=[0.25,0.4,0.55,0.7,0.85,1.0]; res={f:[] for f in fr}; rng=np.random.default_rng(0)
for rep in range(4):
    for a,b in StratifiedKFold(5,shuffle=True,random_state=800+rep).split(XX,SL):
        for f in fr:
            sub=a if f==1.0 else rng.choice(a,int(len(a)*f),replace=False)
            res[f].append((len(sub),cindex(y_t[b],y_e[b],ens(XX.iloc[sub][S1],y_t[sub],y_e[sub],XX.iloc[b][S1]))))
    print("rep",rep,"done %.0fs"%(time.time()-t0),flush=True)
n=np.array([np.mean([r[0] for r in res[f]]) for f in fr]); c=np.array([np.mean([r[1] for r in res[f]]) for f in fr]); se=np.array([np.std([r[1] for r in res[f]])/np.sqrt(len(res[f])) for f in fr])
print("train size:",n.round(0).tolist()); print("mean fold C:",c.round(4).tolist()); print("SE:",se.round(4).tolist())
fn=lambda x,ci,a,b: ci-a*x**(-b)
try:
    p,_=curve_fit(fn,n,c,p0=[0.68,1,0.5],bounds=([0.6,0,0.05],[0.9,100,2.0]),sigma=se,maxfev=20000); print("fit C_inf=%.4f a=%.3f b=%.3f"%tuple(p)); 
    for m in (1.0,2.0,5.0,20.0): print(f"  predicted C at {m:g}x the current training size ({n[-1]*m:.0f} patients): {fn(n[-1]*m,*p):.4f}")
    bs=[]
    for _ in range(300):
        cb=c+rng.normal(0,se)
        try: pb,_=curve_fit(fn,n,cb,p0=p,bounds=([0.6,0,0.05],[0.9,100,2.0]),maxfev=5000); bs.append(pb[0])
        except Exception: pass
    print("  C_inf 90%% interval from refits: [%.3f, %.3f]"%tuple(np.percentile(bs,[5,95])), "(n=%d)"%len(bs))
except Exception as ex: print("fit failed",ex)
