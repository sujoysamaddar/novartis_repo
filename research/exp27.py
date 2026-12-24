from lib import *
from fe_bank import bank
import time
t0=time.time(); D='/home/user/novartis/data'
FOLLOW=("ECG_","QS1_","QS2_","VS_"); FULL=[c for c in BASE if not c.startswith(FOLLOW)]
COUNTS=[c for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT","sae_rate","ctc_rate","ECOG_n") if c in FULL]; ROB=[c for c in FULL if c not in COUNTS]
EX=pd.read_csv('out/prior_extra_train.csv',index_col=0); EX.index=XE.index; XX=pd.concat([XE,EX],axis=1); S1=ROB+list(EX.columns)
G6=bank(D,'train',train.USUBJID.values,train)["G6_interactions"]; G6.index=XX.index
q=np.searchsorted(np.quantile(y_t,[.25,.5,.75]),y_t,side="right"); SL=y_e*4+q
def mk(s1,s2,s3): return lambda Xa,ta,ea,Xb: np.mean([m_lin(Xa,ta,ea,Xb),m_cox(Xa,ta,ea,Xb,seeds=s1),m_et(Xa,ta,ea,Xb,seeds=s2),m_aft(Xa,ta,ea,Xb,seeds=s3)],0)
def cv(Xd,seeds,ens):
    out=[]
    for s in seeds:
        o=np.zeros(len(Xd))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(Xd,SL): o[b]=ens(Xd.iloc[a],y_t[a],y_e[a],Xd.iloc[b])
        out.append(cindex(y_t,y_e,o))
    return np.array(out)
SD=list(range(900,908)); E3=mk((0,1,2),(0,),(0,))
b=cv(XX[S1],SD,E3); g=cv(pd.concat([XX[S1],G6],axis=1),SD,E3); d=g-b
print("INTERACTIONS, 8 fresh repeats: baseline %.4f -> %.4f  gain %+.4f  (min %+.4f, positive in %d of 8)  %.0fs"%(b.mean(),g.mean(),d.mean(),d.min(),(d>0).sum(),time.time()-t0),flush=True)
print("   rule (avg >= +0.002 and > 0 in every repeat):", "PASS" if d.mean()>=0.002 and d.min()>0 else "FAIL")
SD2=list(range(950,956)); base=cv(XX[S1],SD2,mk((0,1,2),(0,),(0,)))
for lab,e in (("more stump seeds (0-9)",mk(tuple(range(10)),(0,),(0,))),("more ET seeds (0-9)",mk((0,1,2),tuple(range(10)),(0,))),("more AFT seeds (0-9)",mk((0,1,2),(0,),tuple(range(10)))),("all members 10 seeds",mk(tuple(range(10)),tuple(range(10)),tuple(range(10))))):
    c=cv(XX[S1],SD2,e); dd=c-base; print(f"BAGGING {lab:26s}: C {c.mean():.4f} vs {base.mean():.4f}  gain {dd.mean():+.4f} (min {dd.min():+.4f})  {time.time()-t0:.0f}s",flush=True)
