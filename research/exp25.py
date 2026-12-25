from lib import *
from lib import _rank
from members2 import *
from lit import lit_score
import time, pickle, itertools
t0=time.time(); D='/home/user/novartis/data'
FOLLOW=("ECG_","QS1_","QS2_","VS_"); FULL=[c for c in BASE if not c.startswith(FOLLOW)]
COUNTS=[c for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT","sae_rate","ctc_rate","ECOG_n") if c in FULL]; ROB=[c for c in FULL if c not in COUNTS]
EX=pd.read_csv('out/prior_extra_train.csv',index_col=0); EX.index=XE.index; XX=pd.concat([XE,EX],axis=1); S1=ROB+list(EX.columns)
CLIN=[c for c in S1 if c.startswith(('AGE','MENO','STAGE','META','LOC','RECSTATUS','HIST','THERAPY','dx_to','ECOG_','pm','rad_since','sur_since'))]
ls,_=lit_score(D,'train'); LIT=ls.reindex(train.USUBJID.values).values.astype(float)
q=np.searchsorted(np.quantile(y_t,[.25,.5,.75]),y_t,side="right"); SL=y_e*4+q
MEM={"ridge":(lambda a,t,e,b:m_lin(a,t,e,b),S1),"stumps":(lambda a,t,e,b:m_cox(a,t,e,b,seeds=(0,1)),S1),"et":(lambda a,t,e,b:m_et(a,t,e,b,seeds=(0,)),S1),"aft":(lambda a,t,e,b:m_aft(a,t,e,b,seeds=(0,)),S1),
     "pair":(m_pair,S1),"horx":(m_horx,S1),"dq":(lambda a,t,e,b:m_lin_dq(a,t,e,b),S1),"clin":(lambda a,t,e,b:m_cox(a,t,e,b,seeds=(0,1)),CLIN),
     "knn":(lambda a,t,e,b:m_knn(a,t,e,b),S1),"aft_stump_n":(lambda a,t,e,b:m_aft_stump(a,t,e,b),S1),"aft_stump_l":(lambda a,t,e,b:m_aft_stump(a,t,e,b,dist="logistic"),S1),"cat":(lambda a,t,e,b:m_cat(a,t,e,b),S1)}
CORE9=["ridge","stumps","et","aft","pair","horx","dq","clin","lit"]; CAND=["knn","aft_stump_n","aft_stump_l","cat"]
def oof_all(seeds):
    out={n:[] for n in list(MEM)+["lit"]}
    for s in seeds:
        o={n:np.zeros(len(XX)) for n in out}
        for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(XX,SL):
            for n,(fn,cols) in MEM.items(): o[n][b]=_rank(fn(XX.iloc[a][cols],y_t[a],y_e[a],XX.iloc[b][cols]))
            o["lit"][b]=_rank(LIT[b])
        for n in out: out[n].append(o[n])
        print(f"   seed {s} done ({time.time()-t0:.0f}s)",flush=True)
    return out
def score(O,names): return np.array([cindex(y_t,y_e,np.mean([O[n][r] for n in names],0)) for r in range(len(O[names[0]]))])
SEL=[600,601,602]; O=oof_all(SEL); base=score(O,CORE9); print("SELECTION seeds: all-9 equal-weight C=%.4f %s"%(base.mean(),np.round(base,4)))
for n in CAND: print(f"   alone {n:12s} C={score(O,[n]).mean():.4f}")
adopt=[]
for n in CAND:
    g=score(O,CORE9+[n])-base; print(f"  all-9 + {n:12s}: gain {g.mean():+.4f} (min repeat {g.min():+.4f})"); 
    if g.mean()>=0.001 and g.min()>0: adopt.append(n)
g=score(O,CORE9+CAND)-base; print(f"  all-9 + all 4 candidates: gain {g.mean():+.4f} (min repeat {g.min():+.4f})")
print("RULE (avg gain >= +0.001 and > 0 in every repeat) passes:",adopt or "none")
if adopt:
    CONF=[700,701,702,703]; O2=oof_all(CONF); b2=score(O2,CORE9); c2=score(O2,CORE9+adopt); print("CONFIRMATION on fresh seeds: all-9 %.4f -> +%s %.4f  (gain %+.4f; per repeat %s)"%(b2.mean(),adopt,c2.mean(),(c2-b2).mean(),np.round(c2-b2,4)))
pickle.dump(O,open('out/exp25.pkl','wb'))
