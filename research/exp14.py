from lib import *
from lib import _rank
from members2 import *
import time, pickle
t0=time.time()
FOLLOW=("ECG_","QS1_","QS2_","VS_")
FULL=[c for c in BASE if not c.startswith(FOLLOW)]
COUNTS=[c for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT","sae_rate","ctc_rate","ECOG_n") if c in FULL]
ROB=[c for c in FULL if c not in COUNTS]
EX=pd.read_csv('out/prior_extra_train.csv',index_col=0); EX.index=XE.index
EX["pm_log_tfi"]=np.log1p(EX.pm_tfi.clip(lower=0)); EX["pm_tfi_le365"]=(EX.pm_tfi<=365).astype(float).where(EX.pm_tfi.notna()); EX["pm_tfi_le730"]=(EX.pm_tfi<=730).astype(float).where(EX.pm_tfi.notna())
EX["pm_recent_any"]=((EX.pm_tfi<=730)|(EX.pm_open>0)).astype(float)
XX=pd.concat([XE,EX],axis=1)
BASEX=[c for c in EX.columns if c not in("pm_log_tfi","pm_tfi_le365","pm_tfi_le730","pm_recent_any")]
S1=ROB+BASEX; S2=ROB+list(EX.columns)
MEM={"ridge":lambda a,t,e,b:m_lin(a,t,e,b),"stumps":lambda a,t,e,b:m_cox(a,t,e,b,seeds=(0,1,2)),"et":lambda a,t,e,b:m_et(a,t,e,b,seeds=(0,)),"aft":lambda a,t,e,b:m_aft(a,t,e,b,seeds=(0,)),"pair":m_pair,"hor":m_hor,"horx":m_horx}
R={}
for sn,cols in (("S1 prior timing",S1),("S2 + derived tfi",S2)):
    for k,fn in MEM.items():
        o3=[]
        for rep in range(3):
            o=np.zeros(len(XX))
            for a,b in StratifiedKFold(5,shuffle=True,random_state=100+rep).split(XX,y_e): o[b]=fn(XX.iloc[a][cols],y_t[a],y_e[a],XX.iloc[b][cols])
            o3.append(o)
        R[(sn,k)]=o3; print(f"{sn:18s} {k:7s} C={np.mean([cindex(y_t,y_e,o) for o in o3]):.4f}",flush=True)
def ens(sn,names): return [np.mean([_rank(R[(sn,n)][r]) for n in names],0) for r in range(3)]
combos={"4-model":["ridge","stumps","et","aft"],"+pair":["ridge","stumps","et","aft","pair"],"+pair+horx":["ridge","stumps","et","aft","pair","horx"],"7-model":list(MEM),"no-aft 6":["ridge","stumps","et","pair","hor","horx"],"ridge+stumps+et":["ridge","stumps","et"]}
for sn in ("S1 prior timing","S2 + derived tfi"):
    for nm,names in combos.items():
        c=[cindex(y_t,y_e,o) for o in ens(sn,names)]; print(f"{sn:18s} {nm:16s} C={np.mean(c):.4f} ± {np.std(c):.4f}")
pickle.dump((R,list(S1),list(S2)),open('out/exp14.pkl','wb')); print("done %.0fs"%(time.time()-t0))
