from lib import *
import time
t0=time.time()
FOLLOW=("ECG_","QS1_","QS2_","VS_"); FULL=[c for c in BASE if not c.startswith(FOLLOW)]
COUNTS=[c for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT","sae_rate","ctc_rate","ECOG_n") if c in FULL]; ROB=[c for c in FULL if c not in COUNTS]
EX=pd.read_csv('out/prior_extra_train.csv',index_col=0); EX.index=XE.index; XX=pd.concat([XE,EX],axis=1); S1=ROB+list(EX.columns)
q=np.searchsorted(np.quantile(y_t,[.25,.5,.75]),y_t,side="right"); SL=y_e*4+q
def ens(Xa,ta,ea,Xb): return np.mean([m_lin(Xa,ta,ea,Xb),m_cox(Xa,ta,ea,Xb,seeds=(0,1,2)),m_et(Xa,ta,ea,Xb,seeds=(0,)),m_aft(Xa,ta,ea,Xb,seeds=(0,))],0)
def cv(seeds,strat):
    out=[]
    for s in seeds:
        o=np.zeros(len(XX))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(XX,strat): o[b]=ens(XX.iloc[a][S1],y_t[a],y_e[a],XX.iloc[b][S1])
        out.append(cindex(y_t,y_e,o))
    return np.array(out)
rows=[]
for label,seeds,strat in (("event-only folds, seeds 100-102 (original selection seeds)",[100,101,102],y_e),("event-only folds, seeds 300-302 (fresh)",[300,301,302],y_e),("event-only folds, seeds 400-405 (fresh)",[400,401,402,403,404,405],y_e),
                           ("event x time-quartile folds, seeds 100-102",[100,101,102],SL),("event x time-quartile folds, seeds 300-302",[300,301,302],SL),("event x time-quartile folds, seeds 400-405",[400,401,402,403,404,405],SL)):
    c=cv(seeds,strat); rows.append((label,c.mean(),c.std(),len(c))); print(f"{label:62s} C={c.mean():.4f} ± {c.std():.4f}  n={len(c)}  ({time.time()-t0:.0f}s)",flush=True)
