from lib import *
from lib import _rank
from members2 import *
from lit import lit_score
from scipy.optimize import minimize
import time, pickle
t0=time.time(); D='/home/user/novartis/data'
FOLLOW=("ECG_","QS1_","QS2_","VS_"); FULL=[c for c in BASE if not c.startswith(FOLLOW)]
COUNTS=[c for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT","sae_rate","ctc_rate","ECOG_n") if c in FULL]; ROB=[c for c in FULL if c not in COUNTS]
EX=pd.read_csv('out/prior_extra_train.csv',index_col=0); EX.index=XE.index; XX=pd.concat([XE,EX],axis=1); S1=ROB+list(EX.columns)
CLIN=[c for c in S1 if c.startswith(('AGE','MENO','STAGE','META','LOC','RECSTATUS','HIST','THERAPY','dx_to','ECOG_','pm','rad_since','sur_since'))]
ls,_=lit_score(D,'train'); LIT=pd.Series(ls.reindex(train.USUBJID.values).values.astype(float),index=XX.index)
q=np.searchsorted(np.quantile(y_t,[.25,.5,.75]),y_t,side="right"); SL=y_e*4+q
MEM={"ridge":(lambda a,t,e,b:m_lin(a,t,e,b),S1),"stumps":(lambda a,t,e,b:m_cox(a,t,e,b,seeds=(0,1)),S1),"et":(lambda a,t,e,b:m_et(a,t,e,b,seeds=(0,)),S1),"aft":(lambda a,t,e,b:m_aft(a,t,e,b,seeds=(0,)),S1),
     "pair":(m_pair,S1),"horx":(m_horx,S1),"dq":(lambda a,t,e,b:m_lin_dq(a,t,e,b),S1),"clin":(lambda a,t,e,b:m_cox(a,t,e,b,seeds=(0,1)),CLIN)}
NAMES=list(MEM)+["lit"]
def meta_weights(M,t,e,l2=5.0):
    """Non-negative weights on member ranks from a Cox partial likelihood (a standard stacking meta-learner for survival data)."""
    o=np.argsort(t); X,tt,ee=M[o],np.asarray(t)[o],np.asarray(e)[o].astype(float); last=np.searchsorted(tt,tt,side="right")-1; first=np.searchsorted(tt,tt,side="left")
    def f(b):
        eta=X@b; eta-=eta.max(); w=np.exp(eta); S=np.cumsum(w[::-1])[::-1][first]; g=-(X.T@ee)+X.T@(w*np.cumsum(ee/S)[last])+l2*b
        return -(ee*(eta-np.log(S))).sum()+0.5*l2*b@b,g
    k=M.shape[1]; r=minimize(f,np.full(k,1.0/k),jac=True,method="L-BFGS-B",bounds=[(0,None)]*k,options={"maxiter":300}); w=r.x; return w/w.sum()
def preds(a,b,Xa_idx_rank=True):
    """Member predictions (ranks) for validation indices b from a model trained on indices a."""
    P={}
    for n,(fn,cols) in MEM.items(): P[n]=_rank(fn(XX.iloc[a][cols],y_t[a],y_e[a],XX.iloc[b][cols]))
    P["lit"]=_rank(LIT.iloc[b].values); return pd.DataFrame(P)
res={k:[] for k in ("base4 equal","all9 equal","diverse fixed 0.7/0.3 + lit .1","stacked (meta Cox)")}; W_all=[]
for rep,seed in enumerate((500,501)):
    outs={k:np.zeros(len(XX)) for k in res}
    for fi,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(XX,SL)):
        inner=pd.DataFrame(np.zeros((len(a),len(NAMES))),columns=NAMES)
        for ia,ib in StratifiedKFold(5,shuffle=True,random_state=seed+1000).split(a,SL[a]): inner.iloc[ib]=preds(a[ia],a[ib]).values
        W=meta_weights(inner.values,y_t[a],y_e[a]); W_all.append(W); Pb=preds(a,b)
        outs["base4 equal"][b]=Pb[["ridge","stumps","et","aft"]].mean(axis=1); outs["all9 equal"][b]=Pb.mean(axis=1)
        div=0.7*Pb[["ridge","stumps","et","aft"]].mean(axis=1)+0.3*Pb[["pair","horx","dq","clin"]].mean(axis=1); outs["diverse fixed 0.7/0.3 + lit .1"][b]=0.9*div+0.1*Pb["lit"]
        outs["stacked (meta Cox)"][b]=Pb.values@W
        print(f"  repeat {rep+1} outer fold {fi+1}/5 done ({time.time()-t0:.0f}s)",flush=True)
    for k in res: res[k].append(cindex(y_t,y_e,outs[k]))
    print({k:round(v[-1],4) for k,v in res.items()},flush=True)
print("\n=== nested stacking vs fixed blends (time-stratified outer folds, meta-learner fitted on inner out-of-fold predictions only)")
for k,v in res.items(): print(f"{k:34s} C={np.mean(v):.4f}  per repeat {np.round(v,4)}")
base=np.array(res["diverse fixed 0.7/0.3 + lit .1"]); st=np.array(res["stacked (meta Cox)"]); print("stacked minus diverse fixed per repeat:",np.round(st-base,4))
Wm=np.mean(W_all,0); print("mean meta weights:",{n:round(float(w),3) for n,w in zip(NAMES,Wm)}); pickle.dump((res,W_all,NAMES),open('out/exp24.pkl','wb'))
