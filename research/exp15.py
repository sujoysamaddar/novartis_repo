from lib import *
from lib import _rank
import time, itertools
t0=time.time()
FOLLOW=("ECG_","QS1_","QS2_","VS_")
FULL=[c for c in BASE if not c.startswith(FOLLOW)]
COUNTS=[c for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT","sae_rate","ctc_rate","ECOG_n") if c in FULL]
ROB=[c for c in FULL if c not in COUNTS]
EX=pd.read_csv('out/prior_extra_train.csv',index_col=0); EX.index=XE.index; XX=pd.concat([XE,EX],axis=1); S1=ROB+list(EX.columns)
def aft(Xa,ta,ea,Xb,scale=1.0,depth=2,n=400,eta=0.02,dist="normal",mcw=10,lam=10):
    d=xgb.DMatrix(Xa); d.set_float_info("label_lower_bound",ta.astype(float)); d.set_float_info("label_upper_bound",np.where(ea==1,ta,np.inf).astype(float))
    P=dict(objective="survival:aft",aft_loss_distribution=dist,aft_loss_distribution_scale=scale,max_depth=depth,eta=eta,subsample=0.7,colsample_bytree=0.5,min_child_weight=mcw,reg_lambda=lam,nthread=4,seed=0)
    return -_rank(xgb.train(P,d,n).predict(xgb.DMatrix(Xb)))
def cv(fn,reps=3,**kw):
    cs_=[]
    for rep in range(reps):
        o=np.zeros(len(XX))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=100+rep).split(XX,y_e): o[b]=fn(XX.iloc[a][S1],y_t[a],y_e[a],XX.iloc[b][S1],**kw)
        cs_.append(cindex(y_t,y_e,o))
    return np.mean(cs_),np.std(cs_)
print("default",cv(aft),flush=True)
for scale,depth,n in ((0.5,2,400),(1.5,2,400),(2.0,2,400),(1.0,1,600),(1.0,3,300),(1.0,2,250),(1.0,2,600),(1.5,3,300)):
    m,s=cv(aft,scale=scale,depth=depth,n=n); print(f"scale={scale} depth={depth} n={n}: {m:.4f} ± {s:.4f} ({time.time()-t0:.0f}s)",flush=True)
for dist in ("logistic","extreme"):
    m,s=cv(aft,dist=dist); print(f"dist={dist}: {m:.4f} ± {s:.4f}",flush=True)
