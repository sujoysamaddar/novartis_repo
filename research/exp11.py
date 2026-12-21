from lib import *
from lib import _rank
import time
t0=time.time()
FOLLOW=("ECG_","QS1_","QS2_","VS_"); PRI=("pmed","rad_","sur_")
FULL=[c for c in BASE if not c.startswith(FOLLOW)]
COUNTS=[c for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT","sae_rate","ctc_rate","ECOG_n") if c in FULL]
ROBUST=[c for c in FULL if c not in COUNTS]
print("removed count/schedule features:",COUNTS,"| FULL",len(FULL),"ROBUST",len(ROBUST))
def ens(Xa,ta,ea,Xb): return np.mean([m_lin(Xa,ta,ea,Xb),m_cox(Xa,ta,ea,Xb,seeds=(0,1,2)),m_et(Xa,ta,ea,Xb,seeds=(0,)),m_aft(Xa,ta,ea,Xb,seeds=(0,))],0)
def shift(Xb,Xtr_,seed):
    rg=np.random.default_rng(seed); X=Xb.copy()
    for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT"):
        if c in X: X[c]=X[c]+rg.poisson(max(float(np.nanmean(Xtr_[c])),0.5),len(X))
    if "sae_rate" in X: X["sae_rate"]=X["SAECOUNT"]
    if "ctc_rate" in X: X["ctc_rate"]=X["CTCCOUNT"]
    for c in [c for c in X.columns if c.endswith("_n")]: X[c]=np.nanquantile(Xtr_[c].values,0.9)
    return X
rows=[]
for nm,cols in (("FULL",FULL),("ROBUST (no counts)",ROBUST)):
    cs_,ss_,sb_=[],[],[]
    for rep in range(3):
        o=np.zeros(len(XE)); os_=np.zeros(len(XE))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=100+rep).split(XE,y_e):
            Xa,Xb=XE.iloc[a][cols],XE.iloc[b][cols]; o[b]=ens(Xa,y_t[a],y_e[a],Xb); os_[b]=ens(Xa,y_t[a],y_e[a],shift(Xb,XE.iloc[a][cols],rep*100+b[0]))
        cs_.append(cindex(y_t,y_e,o)); ss_.append(cindex(y_t,y_e,os_))
    rows.append({"variant":nm,"n_feat":len(cols),"C_clean":np.mean(cs_),"C_shifted":np.mean(ss_),"loss_under_shift":np.mean(cs_)-np.mean(ss_),"sd_clean":np.std(cs_)}); print(rows[-1],"(%.0fs)"%(time.time()-t0),flush=True)
pd.DataFrame(rows).to_csv('out/robust_counts.csv',index=False)
