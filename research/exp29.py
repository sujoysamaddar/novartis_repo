"""Hyper-parameter search under the pre-set rule. Stage 1: random/grid search per member on selection seeds 600-602 inside the REAL blend
(0.9 x (0.7 base4 + 0.3 extras4) + 0.1 literature prior, registry weights). Stage 2: confirm the best settings together on fresh seeds."""
from lib import *
from lib import _rank
from members2 import m_pair, m_horx, m_lin_dq
import pickle, time, itertools, sys
import xgboost as xgb
from sklearn.ensemble import ExtraTreesRegressor
t0=time.time(); rng=np.random.default_rng(42)
FOLLOW=("ECG_","QS1_","QS2_","VS_"); FULL=[c for c in BASE if not c.startswith(FOLLOW)]
COUNTS=[c for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT","sae_rate","ctc_rate","ECOG_n") if c in FULL]; ROB=[c for c in FULL if c not in COUNTS]
EX=pd.read_csv('out/prior_extra_train.csv',index_col=0); EX.index=XE.index; XX=pd.concat([XE,EX],axis=1); S1=ROB+list(EX.columns)
CLIN=[c for c in S1 if c.startswith(('AGE','MENO','STAGE','META','LOC','RECSTATUS','HIST','THERAPY','dx_to','ECOG_','pm','rad_since','sur_since'))]
q=np.searchsorted(np.quantile(y_t,[.25,.5,.75]),y_t,side="right"); SL=y_e*4+q
O=pickle.load(open('out/exp25.pkl','rb')); SEL=[600,601,602]
blend=lambda d: 0.9*(0.7*np.mean([d[k] for k in ("ridge","stumps","et","aft")],0)+0.3*np.mean([d[k] for k in ("pair","horx","dq","clin")],0))+0.1*d["lit"]
BASEOOF=[{k:O[k][r] for k in ("ridge","stumps","et","aft","pair","horx","dq","clin","lit")} for r in range(3)]
base=np.array([cindex(y_t,y_e,blend(d)) for d in BASEOOF]); print("baseline blend on selection seeds: %.4f %s"%(base.mean(),np.round(base,4)),flush=True)
def zs(Xa,Xb):
    mu,sd=Xa.mean(),Xa.std().replace(0,1); f=lambda X:((X-mu)/sd).fillna(0).clip(-5,5).values; return f(Xa),f(Xb)
# ---- parametrised members
def p_ridge(l2): return lambda a,t,e,b:_rank(zs(a,b)[1]@ridge_cox_fit(zs(a,b)[0],t,e,l2))
def p_stump(depth,eta,n,col,mcw,lam):
    def f(a,t,e,b):
        P=dict(max_depth=depth,eta=eta,subsample=0.7,colsample_bytree=col,min_child_weight=mcw,reg_lambda=lam,objective="survival:cox",nthread=4)
        return np.mean([_rank(xgb.train({**P,"seed":s},xgb.DMatrix(a,label=lab(t,e)),n).predict(xgb.DMatrix(b),output_margin=True)) for s in (0,1)],0)
    return f
def p_et(leaf,mf,ne=300):
    def f(a,t,e,b):
        o=np.argsort(t); ee=np.asarray(e)[o].astype(float); H=np.cumsum(ee/(len(ee)-np.arange(len(ee)))); mart=np.empty(len(ee)); mart[o]=ee-H
        A,B=a.fillna(a.median()),b.fillna(a.median()); return np.mean([_rank(ExtraTreesRegressor(ne,min_samples_leaf=leaf,max_features=mf,n_jobs=4,random_state=s).fit(A,mart).predict(B)) for s in (0,1)],0)
    return f
def p_aft(depth,eta,n,col,scale):
    def f(a,t,e,b):
        out=[]
        for s in (0,1):
            d=xgb.DMatrix(a); d.set_float_info("label_lower_bound",t.astype(float)); d.set_float_info("label_upper_bound",np.where(e==1,t,np.inf).astype(float))
            P=dict(objective="survival:aft",aft_loss_distribution="normal",aft_loss_distribution_scale=scale,max_depth=depth,eta=eta,subsample=0.7,colsample_bytree=col,min_child_weight=10,reg_lambda=10,nthread=4,seed=s)
            out.append(-_rank(xgb.train(P,d,n).predict(xgb.DMatrix(b))))
        return np.mean(out,0)
    return f
def p_pair(lam): return lambda a,t,e,b:m_pair(a,t,e,b,lam=lam)
def p_dq(l2): return lambda a,t,e,b:m_lin_dq(a,t,e,b,l2=l2)
def p_clin(depth,eta,n):
    def f(a,t,e,b):
        P=dict(max_depth=depth,eta=eta,subsample=0.7,colsample_bytree=0.5,min_child_weight=10,reg_lambda=10,objective="survival:cox",nthread=4)
        return np.mean([_rank(xgb.train({**P,"seed":s},xgb.DMatrix(a[CLIN],label=lab(t,e)),n).predict(xgb.DMatrix(b[CLIN]),output_margin=True)) for s in (0,1)],0)
    return f
SPACE={
 "ridge":[("l2=%g"%l,p_ridge(l)) for l in (500,50,100,200,1000,2000,4000)],
 "stumps":[("d%d eta%.3f n%d col%.1f mcw%d lam%d"%c,p_stump(*c)) for c in [(1,0.02,500,0.5,10,10)]+[(int(rng.choice([1,2])),float(rng.choice([0.01,0.02,0.04])),int(rng.choice([250,500,800])),float(rng.choice([0.3,0.5,0.7])),int(rng.choice([5,10,20])),int(rng.choice([1,10,30]))) for _ in range(17)]],
 "et":[("leaf%d mf%.1f"%c,p_et(*c)) for c in [(25,0.3)]+[(l,m) for l in (10,15,40,60) for m in (0.2,0.3,0.5,0.7) if (l,m)!=(25,0.3)][:11]],
 "aft":[("d%d eta%.3f n%d col%.1f scale%.1f"%c,p_aft(*c)) for c in [(2,0.02,400,0.5,1.0)]+[(int(rng.choice([1,2,3])),float(rng.choice([0.01,0.02,0.04])),int(rng.choice([200,400,700])),float(rng.choice([0.3,0.5,0.7])),float(rng.choice([0.5,0.75,1.0,1.5]))) for _ in range(11)]],
 "pair":[("lam=%g"%l,p_pair(l)) for l in (0.05,0.01,0.2,1.0)],
 "dq":[("l2=%g"%l,p_dq(l)) for l in (500,50,200,1000,2000)],
 "clin":[("d%d eta%.3f n%d"%c,p_clin(*c)) for c in [(1,0.02,500),(1,0.01,500),(1,0.04,300),(2,0.02,300),(1,0.02,250)]],
}
STAGE=sys.argv[1] if len(sys.argv)>1 else "1"
def oof_of(fn,seeds):
    res=[]
    for s in seeds:
        o=np.zeros(len(XX))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(XX,SL): o[b]=fn(XX.iloc[a][S1],y_t[a],y_e[a],XX.iloc[b][S1])
        res.append(o)
    return res
best={}; table=[]
for mem,cands in SPACE.items():
    rows=[]
    for name,fn in cands:
        oo=oof_of(fn,SEL); sc=np.array([cindex(y_t,y_e,blend({**BASEOOF[r],mem:oo[r]})) for r in range(3)]); rows.append((sc.mean()-base.mean(),sc.min()-base[sc.argmin()],name,oo))
    rows.sort(key=lambda x:-x[0]); b0=rows[0]; best[mem]=(b0[2],b0[3],cands[[c[0] for c in cands].index(b0[2])][1])
    cur=[r for r in rows if r[2]==cands[0][0]][0]
    print(f"{mem:7s} current ({cands[0][0]}): blend gain {cur[0]:+.4f} | BEST ({b0[2]}): blend gain {b0[0]:+.4f} (worst repeat {b0[1]:+.4f}) | tried {len(cands)} ({time.time()-t0:.0f}s)",flush=True)
    table.append((mem,cands[0][0],b0[2],cur[0],b0[0]))
pickle.dump({k:v[0] for k,v in best.items()},open('out/exp29_best.pkl','wb'))
# ---- stage 2: confirm the best settings of all members TOGETHER on fresh seeds against the baseline settings
CONF=[900,901,902,903,904,905]; names={mem:v[0] for mem,v in best.items()}
tuned={mem:best[mem][2] for mem in best}; cur={mem:SPACE[mem][0][1] for mem in SPACE}
def lit_oof(seed_list):
    from lit import lit_score
    ls,_=lit_score('/home/user/novartis/data','train'); LIT=ls.reindex(train.USUBJID.values).values.astype(float); return _rank(LIT)
LIT=lit_oof(None); gains=[]
for s in CONF:
    ob={m:oof_of(cur[m],[s])[0] for m in cur}; ot={m:oof_of(tuned[m],[s])[0] for m in tuned}; ob["lit"]=ot["lit"]=LIT
    cb,ct=cindex(y_t,y_e,blend(ob)),cindex(y_t,y_e,blend(ot)); gains.append(ct-cb); print(f"  fresh seed {s}: baseline {cb:.4f} -> tuned {ct:.4f} ({ct-cb:+.4f}) ({time.time()-t0:.0f}s)",flush=True)
g=np.array(gains); print("\nCONFIRMATION on 6 fresh seeds: mean gain %+.4f, min %+.4f, positive in %d of 6"%(g.mean(),g.min(),(g>0).sum()))
print("RULE (mean >= +0.002 and positive in every repeat):","PASS" if g.mean()>=0.002 and g.min()>0 else "FAIL")
print("tuned settings:",names)
