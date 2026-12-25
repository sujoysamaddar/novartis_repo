from lib import *
from lib import _rank
from lit import *
import pickle
D='/home/user/novartis/data'
ls,LX=lit_score(D,'train'); ls=ls.reindex(train.USUBJID.values).values.astype(float); LX=LX.reindex(train.USUBJID.values)
print("literature factors: prevalence / mean in registry\n",LX.mean().round(3).to_string())
print("\nzero-training literature score, Harrell C on all 1146 registry patients: %.4f"%cindex(y_t,y_e,ls))
print("single-factor C (sign = literature direction):")
for k,w in LIT_W.items(): print(f"  {k:20s} weight {w:+.3f}  C={cindex(y_t,y_e,np.sign(w)*LX[k].values):.4f}")
R=pickle.load(open('out/exp16.pkl','rb'))
def div(r): 
    base=np.mean([_rank(R[k][r]) for k in("ridge","stumps","et","aft")],0); ext=np.mean([_rank(R[k][r]) for k in("pair","horx","dq","clin")],0); return 0.7*base+0.3*ext
res={}
for w in (0,0.05,0.10,0.15,0.20,0.30):
    cs_=[]
    for rep in range(3):
        o=np.zeros(len(y_t))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=100+rep).split(XE,y_e): o[b]=(1-w)*_rank(div(rep)[b])+w*_rank(ls[b])     # literature rank taken within each validation fold
        cs_.append(cindex(y_t,y_e,o))
    res[w]=cs_; print(f"literature weight {w:.2f}: CV C={np.mean(cs_):.4f} ± {np.std(cs_):.4f}  per repeat {np.round(cs_,4)}")
print("paired gain per repeat at w=0.10:",np.round(np.array(res[0.10])-np.array(res[0]),4))
