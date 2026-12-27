"""Three untested ideas under the pre-set rule (mean gain >= +0.001, positive on every selection seed): (1) recode the prior's treatment-free-interval term with the cut-off the data preferred,
(2) re-tune the extras share of the blend, (3) average the full model with the model that has no prior-therapy features (a diversification hedge; its registry cost is what is measured)."""
import sys, warnings; warnings.filterwarnings("ignore")
src=open('exp31.py').read().split("df,alone=evaluate")[0]; exec(src)
PRIOR_PFX=("pmed","pm_","rad_","sur_"); HEDGE_COLS=[c for c in S1 if not c.startswith(PRIOR_PFX)]
tfi=XX["pm_tfi"].values; lf=LFdf.copy(); k0=list(lf.columns).index("tfi_le_12m")
def lit_variant(cut_days,beta):
    f=lf.copy(); f["tfi_le_12m"]=np.where(np.isnan(tfi),0.0,(tfi<=cut_days).astype(float)); w=dict(LIT_W); w["tfi_le_12m"]=beta
    return _rank(sum(w[k]*f[k] for k in f.columns).values)
LV={"prior with 30-month TFI (published beta 0.81)":lit_variant(913,0.8066),"prior with 30-month TFI (data beta 0.59)":lit_variant(913,0.59)}
memh=lambda fn:(lambda a,b:fn(XX.iloc[a][HEDGE_COLS],y_t[a],y_e[a],XX.iloc[b][HEDGE_COLS]))
CLINH=[c for c in CLIN if not c.startswith(PRIOR_PFX)]
def p_clinh(a,t,e,b):
    P=dict(max_depth=1,eta=0.02,subsample=0.7,colsample_bytree=0.5,min_child_weight=10,reg_lambda=10,objective="survival:cox",nthread=4)
    return np.mean([_rank(xgb.train({**P,"seed":s_},xgb.DMatrix(a[CLINH],label=lab(t,e)),500).predict(xgb.DMatrix(b[CLINH]),output_margin=True)) for s_ in (0,1)],0)
HTUN=dict(TUN,clin=p_clinh)
def bl(d,lit_w=0.20,ex=0.30,lit=None): 
    return (1-lit_w)*((1-ex)*np.mean([d["ridge"],d["stumps"],d["et"],d["aft"]],0)+ex*np.mean([d["pair"],d["horx"],d["dq"],d["clin"]],0))+lit_w*(d["lit"] if lit is None else lit)
rows=[]
for s in [600,601,602]:
    d={m:oofi(mem(f),s) for m,f in TUN.items()}; d["horx"]=oofi(mem(lambda a,t,e,b:m_horx(a,t,e,b)),s); d["lit"]=LITR; cb=cindex(y_t,y_e,bl(d)); r={"seed":s,"baseline":cb}
    for k,v in LV.items(): r[k]=cindex(y_t,y_e,bl(d,lit=v))-cb
    for ex in (0.2,0.4,0.5): r[f"extras share {ex}"]=cindex(y_t,y_e,bl(d,ex=ex))-cb
    h={m:oofi(memh(f),s) for m,f in HTUN.items()}; h["horx"]=oofi(memh(lambda a,t,e,b:m_horx(a,t,e,b)),s); h["lit"]=LITR; bh=bl(h); r["hedge model alone"]=cindex(y_t,y_e,bh)-cb
    for w in (0.2,0.3,0.5): r[f"average with hedge (hedge share {w})"]=cindex(y_t,y_e,(1-w)*bl(d)+w*bh)-cb
    rows.append(r); print("seed",s,"baseline %.4f"%cb,flush=True)
df=pd.DataFrame(rows).set_index("seed"); g=df.drop(columns="baseline")
summ=pd.DataFrame({"mean gain":g.mean(),"min gain":g.min(),"positive on":(g>0).sum()}).round(4).sort_values("mean gain",ascending=False); print(summ.to_string())
print("prior alone: published %.4f | 30-month TFI (published beta) %.4f | 30-month TFI (data beta) %.4f"%(cindex(y_t,y_e,LITR),cindex(y_t,y_e,LV["prior with 30-month TFI (published beta 0.81)"]),cindex(y_t,y_e,LV["prior with 30-month TFI (data beta 0.59)"])))
ok=summ[(summ["mean gain"]>=0.001)&(summ["min gain"]>0)]; print("RULE passes:",list(ok.index) or "none")
