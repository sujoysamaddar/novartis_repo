from lib import *
from lib import _rank
from prior2 import prior_extra
import time
t0=time.time()
FOLLOW=("ECG_","QS1_","QS2_","VS_")
FULL=[c for c in BASE if not c.startswith(FOLLOW)]
COUNTS=[c for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT","sae_rate","ctc_rate","ECOG_n") if c in FULL]
ROB=[c for c in FULL if c not in COUNTS]
EX=prior_extra('/home/user/novartis/data','train',train.USUBJID.values); EX.index=XE.index
print("extra features:",list(EX.columns)); print("coverage (non-null share):",EX.notna().mean().round(2).to_dict())
XX=pd.concat([XE,EX],axis=1)
u=pd.Series({c:cindex(y_t,y_e,EX[c].fillna(EX[c].median()).values) for c in EX}); print("univariate C:\n",u.round(3).sort_values().to_string())
def ens(Xa,ta,ea,Xb): return np.mean([m_lin(Xa,ta,ea,Xb),m_cox(Xa,ta,ea,Xb,seeds=(0,1,2)),m_et(Xa,ta,ea,Xb,seeds=(0,)),m_aft(Xa,ta,ea,Xb,seeds=(0,))],0)
sets={"ROB (current)":ROB,"ROB + prior timing":ROB+list(EX.columns),"ROB + prior timing (core subset)":ROB+[c for c in EX if c in("pm_tfi","pm_end_max","pm_ended_365","pm_ended_730","pm_cov_1825","pm_last_dur","pm_open","pm_first_start")]}
for nm,cols in sets.items():
    cs_=[]
    for rep in range(3):
        o=np.zeros(len(XX))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=100+rep).split(XX,y_e): o[b]=ens(XX.iloc[a][cols],y_t[a],y_e[a],XX.iloc[b][cols])
        cs_.append(cindex(y_t,y_e,o))
    print(f"{nm:34s} n={len(cols):3d} C={np.mean(cs_):.4f} ± {np.std(cs_):.4f}  per-repeat {np.round(cs_,4)} ({time.time()-t0:.0f}s)",flush=True)
EX.to_csv('out/prior_extra_train.csv')
