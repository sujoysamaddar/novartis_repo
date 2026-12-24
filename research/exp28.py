from lib import *
from lib import _rank
from members2 import *
import pickle, time
import xgboost as xgb
t0=time.time()
FOLLOW=("ECG_","QS1_","QS2_","VS_"); FULL=[c for c in BASE if not c.startswith(FOLLOW)]
COUNTS=[c for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT","sae_rate","ctc_rate","ECOG_n") if c in FULL]; ROB=[c for c in FULL if c not in COUNTS]
EX=pd.read_csv('out/prior_extra_train.csv',index_col=0); EX.index=XE.index; XX=pd.concat([XE,EX],axis=1); S1=ROB+list(EX.columns)
q=np.searchsorted(np.quantile(y_t,[.25,.5,.75]),y_t,side="right"); SL=y_e*4+q
O=pickle.load(open('out/exp25.pkl','rb')); CORE9=["ridge","stumps","et","aft","pair","horx","dq","clin","lit"]
def km_rmst(t,e,tau):
    o=np.argsort(t,kind="stable"); t,e=t[o],e[o]; n=len(t); at=n-np.arange(n); s=np.cumprod(1-e/at)
    # RMST = integral of the KM step function from 0 to tau
    x=np.minimum(t,tau); keep=t<=tau; knots=np.r_[0,x[keep]]; vals=np.r_[1,s[keep]]; widths=np.diff(np.r_[knots,tau]); return float(np.sum(vals*widths))
def pseudo(t,e,tau):
    n=len(t); th=km_rmst(t,e,tau); idx=np.arange(n); return np.array([n*th-(n-1)*km_rmst(t[idx!=i],e[idx!=i],tau) for i in range(n)])
def zs(Xa,Xb):
    mu,sd=Xa.mean(),Xa.std().replace(0,1); f=lambda X:((X-mu)/sd).fillna(0).clip(-5,5).values; return f(Xa),f(Xb)
def m_pseudo_ridge(Xa,ta,ea,Xb,tau=1460,l2=300.0):
    A,B=zs(Xa,Xb); y=pseudo(ta,ea,tau); y=y-y.mean(); w=np.linalg.solve(A.T@A+l2*np.eye(A.shape[1]),A.T@y); return _rank(-(B@w))
def m_pseudo_xgb(Xa,ta,ea,Xb,tau=1460):
    y=pseudo(ta,ea,tau); m=xgb.XGBRegressor(n_estimators=300,max_depth=2,learning_rate=0.03,subsample=0.7,colsample_bytree=0.5,min_child_weight=10,reg_lambda=10,n_jobs=4,verbosity=0,random_state=0); m.fit(Xa,y); return _rank(-m.predict(Xb))
def m_cox2(Xa,ta,ea,Xb):
    d=xgb.DMatrix(Xa,label=np.where(ea==1,ta,-ta)); P=dict(objective="survival:cox",max_depth=2,eta=0.03,subsample=0.7,colsample_bytree=0.5,min_child_weight=10,reg_lambda=10,nthread=4,seed=0); return _rank(xgb.train(P,d,350).predict(xgb.DMatrix(Xb)))
CAND={"pseudo_ridge_4y":lambda a,t,e,b:m_pseudo_ridge(a,t,e,b),"pseudo_ridge_2y":lambda a,t,e,b:m_pseudo_ridge(a,t,e,b,tau=730),"pseudo_xgb_4y":lambda a,t,e,b:m_pseudo_xgb(a,t,e,b),"cox_depth2":m_cox2}
SEEDS=[600,601,602]; res={k:[] for k in CAND}
for si,s in enumerate(SEEDS):
    o={k:np.zeros(len(XX)) for k in CAND}
    for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(XX,SL):
        for k,fn in CAND.items(): o[k][b]=fn(XX.iloc[a][S1],y_t[a],y_e[a],XX.iloc[b][S1])
    for k in CAND: res[k].append(o[k])
    print(f"seed {s} done ({time.time()-t0:.0f}s)",flush=True)
score=lambda arrs:np.array([cindex(y_t,y_e,np.mean([a[r] for a in arrs],0)) for r in range(3)])
core=[O[n] for n in CORE9]; base=score(core); print("CORE9 (selection seeds 600-602): %.4f %s"%(base.mean(),np.round(base,4)))
adopt=[]
for k in CAND:
    alone=np.mean([cindex(y_t,y_e,res[k][r]) for r in range(3)]); g=score(core+[res[k]])-base
    print(f"  {k:16s} alone C={alone:.4f} | blend gain {g.mean():+.4f} (min {g.min():+.4f})"); 
    if g.mean()>=0.001 and g.min()>0: adopt.append(k)
g=score(core+[res[k] for k in CAND])-base; print(f"  all 4 together gain {g.mean():+.4f} (min {g.min():+.4f})")
print("RULE passes:",adopt or "none"); pickle.dump(res,open('out/exp28.pkl','wb'))
