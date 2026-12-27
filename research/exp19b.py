from lib import *
from lib import _rank
from members2 import *
from lit import lit_score
import pickle, time
t0=time.time(); D='/home/user/novartis/data'
FOLLOW=("ECG_","QS1_","QS2_","VS_")
FULL=[c for c in BASE if not c.startswith(FOLLOW)]
COUNTS=[c for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT","sae_rate","ctc_rate","ECOG_n") if c in FULL]
ROB=[c for c in FULL if c not in COUNTS]
EX=pd.read_csv('out/prior_extra_train.csv',index_col=0); EX.index=XE.index; XX=pd.concat([XE,EX],axis=1); S1=ROB+list(EX.columns)
ECOGC=[c for c in S1 if c.startswith("ECOG_")]; print("ECOG columns in features:",ECOGC)
TRIAL=[c for c in S1 if c not in ECOGC or c=="ECOG_ECOG_first"]              # trial-style: only the baseline ECOG, no visit-schedule-dependent summaries
print("registry feature set",len(S1),"| trial feature set",len(TRIAL))
ls,_=lit_score(D,'train'); LIT=ls.reindex(train.USUBJID.values).values.astype(float)
CLIN=lambda cols:[c for c in cols if c.startswith(('AGE','MENO','STAGE','META','LOC','RECSTATUS','HIST','THERAPY','dx_to','ECOG_','pm','rad_since','sur_since'))]
def blend_pred(Xa,ta,ea,Xb,cols,w_lit=0.10,mix=(0.7,0.3),idxb=None):
    A,B=Xa[cols],Xb[cols]; cl=CLIN(cols)
    base=np.mean([m_lin(A,ta,ea,B),m_cox(A,ta,ea,B,seeds=(0,1,2)),m_et(A,ta,ea,B,seeds=(0,)),m_aft(A,ta,ea,B,seeds=(0,))],0)
    ext=np.mean([m_pair(A,ta,ea,B),m_horx(A,ta,ea,B),m_lin_dq(A,ta,ea,B),m_cox(A[cl],ta,ea,B[cl],seeds=(0,1,2))],0)
    out=mix[0]*base+mix[1]*ext
    return (1-w_lit)*out+w_lit*_rank(LIT[idxb])
# ---- trial-like ECOG schedule simulation: keep only records near protocol days 0/28/56/84, recompute ECOG summaries
ec=pd.read_csv(f'{D}/train/ECOG.csv')
def protocol_ecog(ids):
    out={}
    for u in ids:
        x=ec[ec.USUBJID==u]
        if x.empty: continue
        keep=[]
        for tday in (0,28,56,84):
            w=x[(x.ECOGDAY-tday).abs()<=7]
            if len(w): keep.append(w.iloc[(w.ECOGDAY-tday).abs().argmin()])
        if keep:
            k=pd.DataFrame(keep).sort_values("ECOGDAY"); v=k.ECOG.values
            out[u]={"ECOG_ECOG_first":v[0],"ECOG_ECOG_last":v[-1],"ECOG_ECOG_mean":v.mean(),"ECOG_ECOG_max":v.max(),"ECOG_ECOG_min":v.min(),"ECOG_ECOG_delta":v[-1]-v[0]}
    return pd.DataFrame(out).T.reindex(ids)
PE=protocol_ecog(list(XX.index)); print("protocol-schedule ECOG available for %.0f%% of patients"%(100*PE.notna().any(axis=1).mean()),"(%.0fs)"%(time.time()-t0),flush=True)
def run(cols,shift_ecog):
    cs_=[]
    for rep in range(3):
        o=np.zeros(len(XX))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=100+rep).split(XX,y_e):
            Xb=XX.iloc[b].copy()
            if shift_ecog:
                for c in ECOGC:
                    if c in PE: Xb[c]=PE.iloc[b][c].values
            o[b]=blend_pred(XX.iloc[a],y_t[a],y_e[a],Xb,cols,idxb=b)
        cs_.append(cindex(y_t,y_e,o))
    return np.mean(cs_),np.std(cs_)

def run2(cols,shift_ecog,w_lit,mix):
    cs_=[]
    for rep in range(3):
        o=np.zeros(len(XX))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=100+rep).split(XX,y_e):
            Xb=XX.iloc[b].copy()
            if shift_ecog:
                for c in ECOGC:
                    if c in PE: Xb[c]=PE.iloc[b][c].values
            o[b]=blend_pred(XX.iloc[a],y_t[a],y_e[a],Xb,cols,w_lit=w_lit,mix=mix,idxb=b)
        cs_.append(cindex(y_t,y_e,o))
    return np.mean(cs_)
print("--- study-specific blend weights (registry feature set)")
for nm,(wl,mix) in {"registry default: 0.7 base/0.3 extras, lit 0.10":(0.10,(0.7,0.3)),"robust: 0.5/0.5, lit 0.20":(0.20,(0.5,0.5)),"very robust: 0.3/0.7, lit 0.30":(0.30,(0.3,0.7)),"base only, lit 0":(0.0,(1.0,0.0))}.items():
    c=run2(S1,False,wl,mix); s_=run2(S1,True,wl,mix); print(f"{nm:46s} clean {c:.4f} | protocol-ECOG shift {s_:.4f} | loss {c-s_:+.4f}  ({time.time()-t0:.0f}s)",flush=True)
