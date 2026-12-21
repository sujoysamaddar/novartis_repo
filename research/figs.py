import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O='/home/user/novartis/research/out/'; F='/home/user/novartis/research/figures/'; import os; os.makedirs(F,exist_ok=True)
B,Or,G,R,Gr="#1f77b4","#e66100","#2a9d8f","#c0392b","#8a8a8a"
plt.rcParams.update({"figure.dpi":130,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.25,"font.size":10,"axes.titleweight":"bold"})
res=json.load(open(O+'results1.json'))
# A: model progression (4 repeats of 5-fold CV; mean ± SD of repeat C)
rows=[("v1 production: stumps+ridge, all follow-up feats",0.6275,0.0036,Gr),("+ 19 engineered clinical features (no gain)",0.6212,0.0049,Gr),("Extra-Trees, core features",0.6314,0.0014,B),("Ridge Cox, core features",0.6334,0.0024,B),
      ("Boosted Cox stumps, core features",0.6347,0.0017,B),("AFT boosting, core features",0.6362,0.0037,B),("v2 ensemble (4 models), core features",0.6392,0.0023,Or)]
fig,ax=plt.subplots(figsize=(9,3.8)); y=np.arange(len(rows))[::-1]
for yi,(n,m,s,c) in zip(y,rows): ax.errorbar(m,yi,xerr=s,fmt="o",color=c,capsize=3,ms=7); ax.text(0.6445,yi,f"{m:.3f}",va="center",fontsize=9)
ax.axvline(0.5,color=Gr,ls="--"); ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0.605,0.655)
ax.set_xlabel("Cross-validated C-index (mean ± SD over repeated 5-fold CV)"); ax.set_title("Model development: what helped and what did not"); plt.tight_layout(); plt.savefig(F+"r1_model_progress.png",bbox_inches="tight"); plt.close()
# B: forest + time-split HR
hr=pd.read_csv(O+'hazard_ratios.csv').iloc[::-1].reset_index(drop=True)
fig,ax=plt.subplots(1,2,figsize=(12,4.6),gridspec_kw={"width_ratios":[1.5,1]},sharey=True); y=np.arange(len(hr))
for i,r in hr.iterrows():
    c=R if r.PH_p<.05 else B; ax[0].plot([r.lo,r.hi],[i,i],color=c,lw=2); ax[0].plot(r.HR,i,"s",color=c)
    ax[0].text(2.55,i,f"{r.HR:.2f} ({r.lo:.2f}–{r.hi:.2f})"+("*" if r.PH_p<.05 else ""),va="center",fontsize=8)
ax[0].axvline(1,color="k",lw=.8); ax[0].set_xscale("log"); ax[0].set_xlim(0.4,5.5); ax[0].set_yticks(y); ax[0].set_yticklabels(hr.covariate); ax[0].set_xlabel("Adjusted hazard ratio (log scale)")
ax[0].set_title("Multivariable Cox model (n=1,146; 606 events)"); ax[0].text(0.4,len(hr)-0.2,"red / * = proportional-hazards test p<0.05",fontsize=8,color=R)
for col,lab,c in (("hr_100_400","100–400 d",B),("hr_400_900","400–900 d",G),("hr_900p",">900 d",Or)): ax[1].plot(hr[col],y,"o-",color=c,label=lab,lw=1,ms=5)
ax[1].axvline(1,color="k",lw=.8); ax[1].set_xscale("log"); ax[1].set_xlim(0.5,3.2); ax[1].set_xlabel("HR within follow-up window"); ax[1].legend(frameon=False,fontsize=8); ax[1].set_title("Is the effect constant over time?")
plt.tight_layout(); plt.savefig(F+"r2_hazard_ratios.png",bbox_inches="tight"); plt.close()
# C: SHAP
imp=pd.read_csv(O+'shap_importance.csv').head(12)[::-1]; dep=pd.read_csv(O+'shap_dependence.csv')
fig=plt.figure(figsize=(13,5)); gs=fig.add_gridspec(2,5); a0=fig.add_subplot(gs[:,:2]); a0.barh(imp.feature,imp.share_pct,color=B); a0.set_xlabel("Share of mean |SHAP| (%)"); a0.set_title("Boosted-model attributions")
for v,s in zip(imp.share_pct,range(len(imp))): a0.text(v+.2,s,f"{v:.1f}",va="center",fontsize=8)
for k,f in enumerate(pd.read_csv(O+'shap_importance.csv').feature.head(6)):
    a=fig.add_subplot(gs[k//3,2+k%3]); d=dep[dep.feature==f]; d1=d.dropna(subset=["x_mean"]); a.plot(d1.x_mean,d1.shap_mean,"o-",color=Or,ms=4)
    if d.x_mean.isna().any(): a.axhline(d[d.x_mean.isna()].shap_mean.iloc[0],color=Gr,ls=":",label="missing"); a.legend(frameon=False,fontsize=7)
    a.axhline(0,color="k",lw=.6); a.set_title(f,fontsize=9); a.set_ylabel("SHAP (log-hazard)",fontsize=8)
fig.suptitle("What the model uses: attribution and dependence (positive = higher risk)",fontweight="bold"); plt.tight_layout(); plt.savefig(F+"r3_shap.png",bbox_inches="tight"); plt.close()
# D: shift
sh=pd.read_csv(O+'shift_test.csv'); sh["dir"]=sh.train+" → "+sh.test; fig,ax=plt.subplots(figsize=(10,4)); models=sh.model.unique(); w=.26
for k,(m,c) in enumerate(zip(models,(Gr,Or,G))):
    d=sh[sh.model==m]; ax.bar(np.arange(len(d))+k*w,d.C_transfer,w,color=c,label=m)
    for i,v in enumerate(d.C_transfer): ax.text(i+k*w,v+.003,f"{v:.3f}",ha="center",fontsize=8)
ax.set_xticks(np.arange(2)+w); ax.set_xticklabels(sh["dir"].unique()); ax.set_ylim(0.5,0.66); ax.axhline(.5,color=Gr,ls="--"); ax.set_ylabel("C-index on unseen domain"); ax.legend(frameon=False,fontsize=8,loc="upper left")
ax.set_title("Shift stress test: train on one treatment-history group, test on the other"); plt.tight_layout(); plt.savefig(F+"r4_shift_test.png",bbox_inches="tight"); plt.close()
# E: quintiles
q=pd.DataFrame(res["quintiles"]); fig,ax=plt.subplots(1,2,figsize=(11,3.8))
for a,(c,s,t) in zip(ax,(("pfs_2y","se_2y","2-year"),("pfs_4y","se_4y","4-year"))):
    a.bar(q.group,q[c]*100,yerr=1.96*q[s]*100,color=plt.cm.viridis(np.linspace(.85,.1,5)),capsize=4)
    for g,v,se in zip(q.group,q[c],q[s]): a.text(g,(v+1.96*se)*100+2.5,f"{v*100:.0f}%",ha="center",fontsize=9)
    a.set_xlabel("Predicted risk quintile (1 = lowest)"); a.set_ylabel("Progression-free (%)"); a.set_title(f"{t} PFS by out-of-fold risk quintile (95% CI)"); a.set_ylim(0,100)
plt.suptitle(f"Q5 vs Q1 hazard ratio {res['hr_Q5_vs_Q1']['hr']} (95% CI {res['hr_Q5_vs_Q1']['ci'][0]}–{res['hr_Q5_vs_Q1']['ci'][1]}); log-rank χ²={res['logrank']['chi2']}, p<1e-20",fontsize=10); plt.tight_layout(); plt.savefig(F+"r5_risk_groups.png",bbox_inches="tight"); plt.close()
print("ok")
