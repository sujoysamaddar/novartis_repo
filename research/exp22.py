from lib import *
from lib import _rank
from fe_bank import bank
import time, pickle
t0=time.time(); D='/home/user/novartis/data'
FOLLOW=("ECG_","QS1_","QS2_","VS_"); FULL=[c for c in BASE if not c.startswith(FOLLOW)]
COUNTS=[c for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT","sae_rate","ctc_rate","ECOG_n") if c in FULL]; ROB=[c for c in FULL if c not in COUNTS]
EX=pd.read_csv('out/prior_extra_train.csv',index_col=0); EX.index=XE.index; XX=pd.concat([XE,EX],axis=1); S1=ROB+list(EX.columns)
B=bank(D,'train',train.USUBJID.values,train); 
for k,v in B.items(): v.index=XX.index
print({k:v.shape[1] for k,v in B.items()}, "(%.0fs)"%(time.time()-t0))
def ens(Xa,ta,ea,Xb): return np.mean([m_lin(Xa,ta,ea,Xb),m_cox(Xa,ta,ea,Xb,seeds=(0,1,2)),m_et(Xa,ta,ea,Xb,seeds=(0,)),m_aft(Xa,ta,ea,Xb,seeds=(0,))],0)
def strat_labels():                                   # stratify on event x time quartile (stronger than event only)
    q=np.searchsorted(np.quantile(y_t,[.25,.5,.75]),y_t,side="right"); return y_e*4+q
SL=strat_labels()
def cv(Xd,seeds):
    cs_=[]
    for s in seeds:
        o=np.zeros(len(Xd))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(Xd,SL): o[b]=ens(Xd.iloc[a],y_t[a],y_e[a],Xd.iloc[b])
        cs_.append(cindex(y_t,y_e,o))
    return np.array(cs_)
SEL=[300,301,302]; CONF=[400,401,402,403]
base=cv(XX[S1],SEL); print("baseline S1 (selection seeds): %.4f  per repeat %s (%.0fs)"%(base.mean(),np.round(base,4),time.time()-t0),flush=True)
res={}
for k,v in B.items():
    Xd=pd.concat([XX[S1],v],axis=1); c=cv(Xd,SEL); g=c-base; res[k]=(g.mean(),g.min()); print(f"  + {k:20s} ({v.shape[1]:2d} feats): C={c.mean():.4f}  gain {g.mean():+.4f}  min-repeat gain {g.min():+.4f}  ({time.time()-t0:.0f}s)",flush=True)
adopt=[k for k,(m,mn) in res.items() if m>=0.002 and mn>0]; print("\nRULE (gain >= +0.002 on average AND > 0 in every repeat): pass ->",adopt or "none",flush=True)
pickle.dump((B,res,adopt),open('out/exp22.pkl','wb'))
if adopt:
    Xd=pd.concat([XX[S1]]+[B[k] for k in adopt],axis=1); b2=cv(XX[S1],CONF); c2=cv(Xd,CONF); print("CONFIRMATION on fresh seeds %s: baseline %.4f -> with %s %.4f  (gain %+.4f; per repeat %s)"%(CONF,b2.mean(),adopt,c2.mean(),(c2-b2).mean(),np.round(c2-b2,4)))
