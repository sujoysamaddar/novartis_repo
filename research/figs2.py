import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O='out/'; F='figures/'
B,Or,G,R,Gr="#1f77b4","#e66100","#2a9d8f","#c0392b","#8a8a8a"
plt.rcParams.update({"figure.dpi":130,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.25,"font.size":10,"axes.titleweight":"bold"})
fig,ax=plt.subplots(2,3,figsize=(16,8.6))
# 1 masking
mk=pd.read_csv(O+'masking_stress.csv').pivot(index="scenario",columns="model",values="C").loc[["none","mcar20","mcar50","ecog_missing","prior_missing","prior_none"]]
w=.26
for k,(c,col) in enumerate(zip(mk.columns,(Gr,Or,G))): ax[0,0].bar(np.arange(len(mk))+k*w,mk[c],w,color=col,label=c)
ax[0,0].set_xticks(np.arange(len(mk))+w); ax[0,0].set_xticklabels(["clean","20%\nmasked","50%\nmasked","ECOG\nmissing","prior\nmissing","looks\nnaive"],fontsize=8); ax[0,0].set_ylim(.55,.66); ax[0,0].legend(frameon=False,fontsize=7); ax[0,0].set_title("Trial-like masking of test features (C)")
# 2 learning curve
lc=pd.read_csv(O+'learning_curve.csv'); ax[0,1].errorbar(lc.train_n,lc.C,yerr=lc["sd"],fmt="o-",color=B); ax[0,1].set(title="Learning curve",xlabel="Training patients",ylabel="CV C-index")
# 3 stability
st=pd.read_csv(O+'stability_groups.csv'); ax[0,2].barh(st.group,st.mean_change_when_removed,xerr=[st.mean_change_when_removed-st.lo,st.hi-st.mean_change_when_removed],color=[R if v<-.005 else Gr for v in st.mean_change_when_removed]); ax[0,2].axvline(0,color="k",lw=.8); ax[0,2].set_title("Change in OOB C when a group is removed\n(40 bootstraps, 95% interval)")
# 4 calibration
cal=pd.read_csv(O+'calibration.csv'); ax[1,0].errorbar(cal.pred,cal.obs,yerr=1.96*cal.se,fmt="o",color=Or); ax[1,0].plot([.1,.7],[.1,.7],"k--"); ax[1,0].set(title="Calibration at 2 years (deciles)",xlabel="Predicted risk",ylabel="Observed (Kaplan–Meier)")
# 5 decision curve
dc=pd.read_csv(O+'decision_curve.csv')
for c,col in (("treat_all",Gr),("ensemble",Or),("clinical",B)): ax[1,1].plot(dc.threshold,dc[c],color=col,label=c.replace("_"," "))
ax[1,1].axhline(0,color="k",lw=.8); ax[1,1].set(title="Decision curve (2-year progression)",xlabel="Risk threshold",ylabel="Net benefit",ylim=(-.1,.32)); ax[1,1].legend(frameon=False)
# 6 subgroup
sg=pd.read_csv(O+'subgroups_equity.csv'); sg["lab"]=sg.factor+": "+sg.group+" (n="+sg.n.astype(str)+")"; sg=sg.iloc[::-1].reset_index(drop=True)
ax[1,2].errorbar(sg.C,np.arange(len(sg)),xerr=[sg.C-sg.lo,sg.hi-sg.C],fmt="o",color=B); ax[1,2].axvline(.5,color=Gr,ls="--"); ax[1,2].set_yticks(np.arange(len(sg))); ax[1,2].set_yticklabels(sg.lab,fontsize=8); ax[1,2].set_title("Out-of-fold C by subgroup (95% CI)")
plt.tight_layout(); plt.savefig(F+"r6_critical_checks.png",bbox_inches="tight"); print("ok")
