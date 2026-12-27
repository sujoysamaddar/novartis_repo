import sys, warnings; warnings.filterwarnings("ignore")
src=open('exp31.py').read().split("df,alone=evaluate")[0]; exec(src)
CENT={k:v for k,v in CENT.items() if k in ("centred l2p=1000","centred l2p=3000")}; SHR={}
FRESH=[900,901,902,903,904,905]; rows=[]
for s in FRESH:
    d={m:oofi(mem(f),s) for m,f in TUN.items()}; d["horx"]=oofi(mem(lambda a,t,e,b:m_horx(a,t,e,b)),s); d["lit"]=LITR; cb=cindex(y_t,y_e,blend2(d)); r={"seed":s,"baseline":cb}
    for w in (0.15,0.20,0.30): r[f"lit weight {w}"]=cindex(y_t,y_e,blend2(d,lit_w=w))-cb
    for k,f in CENT.items(): o=oofi(f,s); r[f"replace ridge: {k}"]=cindex(y_t,y_e,blend2({**d,"cent":o},ridge_key="cent"))-cb
    rows.append(r); print("fresh seed",s,"baseline %.4f"%cb,flush=True)
df=pd.DataFrame(rows).set_index("seed"); g=df.drop(columns="baseline")
summ=pd.DataFrame({"mean gain":g.mean(),"min gain":g.min(),"positive on (of 6)":(g>0).sum()}).round(4); print(summ.to_string())
print("\nRULE (mean >= +0.001 and positive on all 6 fresh seeds) passes:",list(summ[(summ["mean gain"]>=0.001)&(summ["min gain"]>0)].index) or "none")
