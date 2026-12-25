"""Stage 2 of the hyper-parameter search: confirm the settings chosen in stage 1 on six FRESH seeds (never used for the search)."""
import sys
src=open('exp29.py').read().split("STAGE=")[0]; exec(src)       # reuse the parametrised members, folds, baseline blend
from members2 import m_horx
def oof1(fn,s):
    o=np.zeros(len(XX))
    for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(XX,SL): o[b]=fn(XX.iloc[a][S1],y_t[a],y_e[a],XX.iloc[b][S1])
    return o
from lit import lit_score
ls,_=lit_score('/home/user/novartis/data','train'); LIT=_rank(ls.reindex(train.USUBJID.values).values.astype(float))
CUR={"ridge":p_ridge(500),"stumps":p_stump(1,0.02,500,0.5,10,10),"et":p_et(25,0.3),"aft":p_aft(2,0.02,400,0.5,1.0),"pair":p_pair(0.05),"dq":p_dq(500),"clin":p_clin(1,0.02,500)}
TUN={"ridge":p_ridge(100),"stumps":p_stump(2,0.04,800,0.7,10,1),"et":p_et(10,0.3),"aft":p_aft(2,0.02,700,0.5,0.5),"pair":p_pair(0.05),"dq":p_dq(50),"clin":p_clin(1,0.02,500)}
FRESH=[900,901,902,903,904,905]; g_all=[]; g_two=[]; t1=time.time()
for s in FRESH:
    hx=oof1(lambda a,t,e,b:m_horx(a,t,e,b),s); ob={m:oof1(f,s) for m,f in CUR.items()}; ob["horx"]=hx; ob["lit"]=LIT
    ot={m:(ob[m] if m in ("pair","clin") else oof1(f,s)) for m,f in TUN.items()}; ot["horx"]=hx; ot["lit"]=LIT
    o2={**ob,"stumps":ot["stumps"],"aft":ot["aft"]}
    cb,ct,c2=cindex(y_t,y_e,blend(ob)),cindex(y_t,y_e,blend(ot)),cindex(y_t,y_e,blend(o2)); g_all.append(ct-cb); g_two.append(c2-cb)
    print(f"fresh seed {s}: baseline {cb:.4f} | all tuned {ct:.4f} ({ct-cb:+.4f}) | stumps+AFT tuned only {c2:.4f} ({c2-cb:+.4f})  ({time.time()-t1:.0f}s)",flush=True)
g=np.array(g_all); h=np.array(g_two)
print("\nPRIMARY (all tuned settings): mean gain %+.4f, min %+.4f, positive in %d of 6 -> RULE (mean >= +0.002 and positive in every repeat): %s"%(g.mean(),g.min(),(g>0).sum(),"PASS" if g.mean()>=0.002 and g.min()>0 else "FAIL"))
print("secondary, descriptive only (stumps + AFT tuned): mean gain %+.4f, min %+.4f, positive in %d of 6"%(h.mean(),h.min(),(h>0).sum()))
