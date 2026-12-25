"""Real-weights test of the TabPFN v2 members (regressor on martingale residuals, classifier on progression by 2 and 4 years) inside the tuned blend."""
import sys, warnings; warnings.filterwarnings("ignore")
src=open('exp29.py').read().split("STAGE=")[0]; exec(src)
from members2 import m_horx
from tabpfn import TabPFNClassifier, TabPFNRegressor
import os
CK=os.environ.get("TABPFN_DIR",".").rstrip("/")+"/"       # folder with tabpfn-v2-regressor.ckpt and tabpfn-v2-classifier.ckpt
CLIN_PREFIX=("AGE","MENO","STAGE","META","LOC","RECSTATUS","HIST","THERAPY","dx_to","ECOG_","pm","rad_since","sur_since")
def inputs(Xa,Xb,cols):
    cols=[c for c in cols if Xa[c].nunique()>1]; med=Xa[cols].median(); return Xa[cols].fillna(med).values.astype(np.float32),Xb[cols].fillna(med).values.astype(np.float32)
def m_reg(Xa,ta,ea,Xb,cols):
    A,B=inputs(Xa,Xb,cols); o=np.argsort(ta); e=np.asarray(ea)[o].astype(float); H=np.cumsum(e/(len(e)-np.arange(len(e)))); mart=np.empty(len(e)); mart[o]=e-H
    m=TabPFNRegressor(model_path=CK+"tabpfn-v2-regressor.ckpt",device="cpu",n_estimators=4,random_state=42,ignore_pretraining_limits=True); return _rank(m.fit(A,mart.astype(np.float32)).predict(B))
def m_clf(Xa,ta,ea,Xb,cols,horizons=(730,1460)):
    A,B=inputs(Xa,Xb,cols); ta=np.asarray(ta); ea=np.asarray(ea); ts=np.unique(ta); G,s=[],1.0
    for u in ts: s*=1-((ta==u)&(ea==0)).sum()/max((ta>=u).sum(),1); G.append(s)
    G=np.array(G); Gf=lambda x:np.maximum(G[np.maximum(np.searchsorted(ts,x,side="right")-1,0)],0.05); rg=np.random.default_rng(7); out=[]
    for h in horizons:
        ev=(ea==1)&(ta<=h); ok=np.where(ev|(ta>h))[0]; w=1.0/Gf(np.minimum(ta[ok],h)); idx=rg.choice(ok,len(ok),replace=True,p=w/w.sum())   # censoring weights applied by resampling
        m=TabPFNClassifier(model_path=CK+"tabpfn-v2-classifier.ckpt",device="cpu",n_estimators=4,random_state=42,ignore_pretraining_limits=True)
        out.append(_rank(m.fit(A[idx],ev[idx].astype(int)).predict_proba(B)[:,1]))
    return np.mean(out,0)
clin=lambda Xa:[c for c in Xa.columns if c.startswith(CLIN_PREFIX)]
CAND={"reg_clin":lambda a,t,e,b:m_reg(a,t,e,b,clin(a)),"clf_clin":lambda a,t,e,b:m_clf(a,t,e,b,clin(a)),"clf_all":lambda a,t,e,b:m_clf(a,t,e,b,list(a.columns)),"reg_all":lambda a,t,e,b:m_reg(a,t,e,b,list(a.columns))}
TUN={"ridge":p_ridge(100),"stumps":p_stump(2,0.04,800,0.7,10,1),"et":p_et(10,0.3),"aft":p_aft(2,0.02,700,0.5,0.5),"pair":p_pair(0.05),"dq":p_dq(50),"clin":p_clin(1,0.02,500)}
from lit import lit_score
ls,_=lit_score('/home/user/novartis/data','train'); LIT=_rank(ls.reindex(train.USUBJID.values).values.astype(float))
def oof1(fn,s):
    o=np.zeros(len(XX))
    for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(XX,SL): o[b]=fn(XX.iloc[a][S1],y_t[a],y_e[a],XX.iloc[b][S1])
    return o
def run(seeds,label):
    rows=[]; alone={k:[] for k in CAND}; t1=time.time()
    for s in seeds:
        d={m:oof1(f,s) for m,f in TUN.items()}; d["horx"]=oof1(lambda a,t,e,b:m_horx(a,t,e,b),s); d["lit"]=LIT; base=blend(d); cb=cindex(y_t,y_e,base)
        P={k:oof1(f,s) for k,f in CAND.items()}
        for k in CAND: alone[k].append(cindex(y_t,y_e,P[k]))
        combos={"reg_clin":["reg_clin"],"clf_clin":["clf_clin"],"clf_all":["clf_all"],"reg_clin+clf_clin":["reg_clin","clf_clin"],"all four":list(CAND)}
        r={"seed":s,"baseline":cb}
        for nm,ks in combos.items():
            part=np.mean([P[k] for k in ks],0)
            for w in (0.10,0.20): r[f"{nm} @{int(w*100)}%"]=cindex(y_t,y_e,_rank((1-w)*base+w*part))-cb
        rows.append(r); print(f"[{label}] seed {s} done ({time.time()-t1:.0f}s) baseline {cb:.4f}",flush=True)
    df=pd.DataFrame(rows).set_index("seed"); return df,alone
df,alone=run([600,601,602],"selection")
print("\nMember alone (C-index of the member by itself, mean of 3 seeds):",{k:round(float(np.mean(v)),4) for k,v in alone.items()})
g=df.drop(columns="baseline"); summ=pd.DataFrame({"mean gain":g.mean(),"min gain":g.min(),"positive in":(g>0).sum()}).round(4); print(summ.to_string())
summ.to_pickle('out/exp30_sel.pkl'); df.to_pickle('out/exp30_sel_raw.pkl')
