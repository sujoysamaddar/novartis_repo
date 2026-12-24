from lib import *
from lib import _rank
from members2 import *
import time, pickle
t0=time.time()
FOLLOW=("ECG_","QS1_","QS2_","VS_")
FULL=[c for c in BASE if not c.startswith(FOLLOW)]
COUNTS=[c for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT","sae_rate","ctc_rate","ECOG_n") if c in FULL]
ROB=[c for c in FULL if c not in COUNTS]
EX=pd.read_csv('out/prior_extra_train.csv',index_col=0); EX.index=XE.index; XX=pd.concat([XE,EX],axis=1); S1=ROB+list(EX.columns)
CLIN=[c for c in S1 if c.startswith(('AGE','MENO','STAGE','META','LOC','RECSTATUS','HIST','THERAPY','dx_to','ECOG_','pm','rad_since','sur_since'))]
print("features S1",len(S1),"| compact clinical",len(CLIN))
def shift(Xb,Xtr_,seed):
    rg=np.random.default_rng(seed); X=Xb.copy()
    for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT"):
        if c in X: X[c]=X[c]+rg.poisson(max(float(np.nanmean(Xtr_[c])),0.5),len(X))
    return X
MEM={"ridge":(lambda a,t,e,b:m_lin(a,t,e,b),S1),"stumps":(lambda a,t,e,b:m_cox(a,t,e,b,seeds=(0,1,2)),S1),"et":(lambda a,t,e,b:m_et(a,t,e,b,seeds=(0,)),S1),"aft":(lambda a,t,e,b:m_aft(a,t,e,b,seeds=(0,)),S1),
     "pair":(m_pair,S1),"horx":(m_horx,S1),"dq":(lambda a,t,e,b:m_lin_dq(a,t,e,b),S1),"clin":(lambda a,t,e,b:m_cox(a,t,e,b,seeds=(0,1,2)),CLIN)}
R={}
for k,(fn,cols) in MEM.items():
    o3=[]
    for rep in range(3):
        o=np.zeros(len(XX))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=100+rep).split(XX,y_e): o[b]=fn(XX.iloc[a][cols],y_t[a],y_e[a],XX.iloc[b][cols])
        o3.append(o)
    R[k]=o3; print(f"{k:7s} C={np.mean([cindex(y_t,y_e,o) for o in o3]):.4f}  ({time.time()-t0:.0f}s)",flush=True)
def blend(wts): return [sum(w*_rank(R[n][r]) for n,w in wts.items())/sum(wts.values()) for r in range(3)]
base={"ridge":1,"stumps":1,"et":1,"aft":1}
cfgs={"v3 base (4 models)":base,
 "base + dq":{**base,"dq":1},
 "base + pair":{**base,"pair":1},
 "base + horx":{**base,"horx":1},
 "base + clin":{**base,"clin":1},
 "diverse: 0.7 base + 0.3 extras (pair,horx,dq,clin)":{**{k:0.7/4 for k in base},"pair":.075,"horx":.075,"dq":.075,"clin":.075},
 "diverse: 0.8 base + 0.2 extras":{**{k:0.8/4 for k in base},"pair":.05,"horx":.05,"dq":.05,"clin":.05},
 "base + dq + clin":{**base,"dq":1,"clin":1}}
print("--- blends: clean CV (3 repeats)")
for nm,w in cfgs.items():
    c=[cindex(y_t,y_e,o) for o in blend(w)]; print(f"{nm:52s} {np.mean(c):.4f} ± {np.std(c):.4f}")
pickle.dump(R,open('out/exp16.pkl','wb')); print("done %.0fs"%(time.time()-t0))
