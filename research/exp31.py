"""Use the literature prior as an INFORMATIVE PRIOR inside the main linear model (penalise towards the published coefficients) and re-tune the prior's blend weight,
instead of only blending a fixed score at 10%. Pre-set rule: mean gain >= +0.001 and positive on every selection seed, then confirmation on fresh seeds."""
import sys, warnings; warnings.filterwarnings("ignore")
src=open('exp29.py').read().split("STAGE=")[0]; exec(src)
from members2 import m_horx
from lit import lit_score, LIT_W
ls,LFdf=lit_score('/home/user/novartis/data','train'); LFdf=LFdf.reindex(train.USUBJID.values); LFv=LFdf.values.astype(float); LITR=_rank(ls.reindex(train.USUBJID.values).values.astype(float)); BP=np.array([LIT_W[k] for k in LFdf.columns])
def cox_off(X,t,e,l2v,off):
    from scipy.optimize import minimize
    o=np.argsort(t); X,t,e,off=X[o],np.asarray(t)[o],np.asarray(e)[o].astype(float),off[o]; last=np.searchsorted(t,t,side="right")-1; first=np.searchsorted(t,t,side="left")
    def f(d):
        eta=X@d+off; eta-=eta.max(); w=np.exp(eta); S=np.cumsum(w[::-1])[::-1][first]; g=-(X.T@e)+X.T@(w*np.cumsum(e/S)[last])+l2v*d
        return -(e*(eta-np.log(S))).sum()+0.5*(l2v*d*d).sum(),g
    return minimize(f,np.zeros(X.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":400}).x
def m_centred(Xa,ta,ea,Xb,LA,LB,l2=100.0,l2p=300.0,only_lit=False):
    mu,sd=LA.mean(0),LA.std(0); sd[sd==0]=1; la,lb=(LA-mu)/sd,(LB-mu)/sd; b0=BP*sd
    if only_lit: l2v=np.full(la.shape[1],l2p); off=la@b0; d=cox_off(la,ta,ea,l2v,off); return _rank(lb@(d+b0))
    A,B=zs(Xa,Xb); Aa,Bb=np.hstack([A,la]),np.hstack([B,lb]); l2v=np.r_[np.full(A.shape[1],l2),np.full(la.shape[1],l2p)]; off=la@b0; d=cox_off(Aa,ta,ea,l2v,off)
    return _rank(B@d[:A.shape[1]]+lb@(d[A.shape[1]:]+b0))
def oofi(fn,s):
    o=np.zeros(len(XX))
    for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(XX,SL): o[b]=fn(a,b)
    return o
TUN={"ridge":p_ridge(100),"stumps":p_stump(2,0.04,800,0.7,10,1),"et":p_et(10,0.3),"aft":p_aft(2,0.02,700,0.5,0.5),"pair":p_pair(0.05),"dq":p_dq(50),"clin":p_clin(1,0.02,500)}
mem=lambda fn:(lambda a,b:fn(XX.iloc[a][S1],y_t[a],y_e[a],XX.iloc[b][S1]))
def blend2(d,lit_w=0.10,ridge_key="ridge",extra_base=None,lit_key="lit"):
    base=[d[ridge_key],d["stumps"],d["et"],d["aft"]]+([d[extra_base]] if extra_base else []); ext=[d["pair"],d["horx"],d["dq"],d["clin"]]
    return (1-lit_w)*(0.7*np.mean(base,0)+0.3*np.mean(ext,0))+lit_w*d[lit_key]
CENT={f"centred l2p={p}":(lambda p:lambda a,b:m_centred(XX.iloc[a][S1],y_t[a],y_e[a],XX.iloc[b][S1],LFv[a],LFv[b],100.0,p))(p) for p in (30,100,300,1000,3000)}
SHR={f"lit-only shrunk l2p={p}":(lambda p:lambda a,b:m_centred(None,y_t[a],y_e[a],None,LFv[a],LFv[b],l2p=p,only_lit=True))(p) for p in (30,100,300,1000)}
def evaluate(seeds,label):
    R=[]; alone={}
    for s in seeds:
        d={m:oofi(mem(f),s) for m,f in TUN.items()}; d["horx"]=oofi(mem(lambda a,t,e,b:m_horx(a,t,e,b)),s); d["lit"]=LITR; cb=cindex(y_t,y_e,blend2(d)); r={"seed":s,"baseline":cb}
        for w in (0.05,0.15,0.20,0.30): r[f"lit weight {w}"]=cindex(y_t,y_e,blend2(d,lit_w=w))-cb
        for k,f in CENT.items():
            o=oofi(f,s); alone.setdefault(k,[]).append(cindex(y_t,y_e,o)); d2={**d,"cent":o}
            r[f"replace ridge: {k}"]=cindex(y_t,y_e,blend2(d2,ridge_key="cent"))-cb; r[f"add as 5th base: {k}"]=cindex(y_t,y_e,blend2(d2,extra_base="cent"))-cb
        for k,f in SHR.items():
            o=oofi(f,s); alone.setdefault(k,[]).append(cindex(y_t,y_e,o)); r[f"replace prior: {k}"]=cindex(y_t,y_e,blend2({**d,"shr":o},lit_key="shr"))-cb
        R.append(r); print(f"[{label}] seed {s} done baseline {cb:.4f}",flush=True)
    return pd.DataFrame(R).set_index("seed"),alone
df,alone=evaluate([600,601,602],"selection")
print("\nalone (C of the component by itself):",{k:round(float(np.mean(v)),4) for k,v in alone.items()},"| published prior alone: %.4f"%cindex(y_t,y_e,LITR))
g=df.drop(columns="baseline"); summ=pd.DataFrame({"mean gain":g.mean(),"min gain":g.min(),"positive on":(g>0).sum()}).round(4).sort_values("mean gain",ascending=False); print(summ.to_string())
passed=summ[(summ["mean gain"]>=0.001)&(summ["min gain"]>0)]; print("\nRULE (mean >= +0.001, positive on all 3 selection seeds) passes:",list(passed.index) or "none"); summ.to_pickle('out/exp31_sel.pkl')
