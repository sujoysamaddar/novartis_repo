from lib import *
from lib import _rank
from members2 import *
import time, warnings
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
warnings.filterwarnings("ignore"); t0=time.time()
FOLLOW=("ECG_","QS1_","QS2_","VS_"); FULL=[c for c in BASE if not c.startswith(FOLLOW)]
COUNTS=[c for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT","sae_rate","ctc_rate","ECOG_n") if c in FULL]; ROB=[c for c in FULL if c not in COUNTS]
EX=pd.read_csv('out/prior_extra_train.csv',index_col=0); EX.index=XE.index; XX=pd.concat([XE,EX],axis=1); S1=ROB+list(EX.columns)
miss=XX[S1].isna().mean(); print("features with missing values: %d of %d | share missing: median %.2f, max %.2f"%((miss>0).sum(),len(S1),miss[miss>0].median(),miss.max()))
print("by size:",{"<10%":int(((miss>0)&(miss<.1)).sum()),"10-30%":int(((miss>=.1)&(miss<.3)).sum()),">=30% (structural: no prior therapy etc.)":int((miss>=.3).sum())})
def prep(Xa, Xb, mode, m=5, seed0=0):
    """Return list of (A,B) standardised matrices. mode: 'median' (current: mean-fill), 'ind' (+missing indicators), 'mi' (multiple imputation of mildly missing cols + indicators)."""
    mu,sd=Xa.mean(),Xa.std().replace(0,1)
    def z(X): return ((X-mu)/sd).clip(-5,5)
    ind_cols=[c for c in Xa.columns if Xa[c].isna().mean()>0.05]
    def ind(X): return X[ind_cols].isna().astype(float).add_suffix("_na").values if ind_cols else np.zeros((len(X),0))
    if mode=="median": return [(z(Xa).fillna(0).values,z(Xb).fillna(0).values)]
    if mode=="ind": return [(np.hstack([z(Xa).fillna(0).values,ind(Xa)]),np.hstack([z(Xb).fillna(0).values,ind(Xb)]))]
    mild=[c for c in Xa.columns if 0<Xa[c].isna().mean()<0.30]; out=[]
    for i in range(m):
        Za,Zb=z(Xa).copy(),z(Xb).copy()
        if mild:
            imp=IterativeImputer(estimator=BayesianRidge(),sample_posterior=True,max_iter=5,random_state=seed0+i,skip_complete=True).fit(Za)
            Ia,Ib=pd.DataFrame(imp.transform(Za),columns=Za.columns,index=Za.index),pd.DataFrame(imp.transform(Zb),columns=Zb.columns,index=Zb.index)
            for c in mild: Za[c],Zb[c]=Ia[c],Ib[c]
        out.append((np.hstack([Za.fillna(0).values,ind(Xa)]),np.hstack([Zb.fillna(0).values,ind(Xb)])))
    return out
def ridge_mi(Xa,ta,ea,Xb,mode):
    preds=[]
    for A,B in prep(Xa,Xb,mode): preds.append(_rank(B@ridge_cox_fit(A,ta,ea,500.0)))
    return np.mean(preds,0)
for mode in ("median","ind","mi"):
    cs_=[]
    for rep in range(3):
        o=np.zeros(len(XX))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=100+rep).split(XX,y_e): o[b]=ridge_mi(XX.iloc[a][S1],y_t[a],y_e[a],XX.iloc[b][S1],mode)
        cs_.append(cindex(y_t,y_e,o))
    print(f"ridge Cox, missing values handled by '{mode:6s}': C={np.mean(cs_):.4f} ± {np.std(cs_):.4f}  per repeat {np.round(cs_,4)}  ({time.time()-t0:.0f}s)",flush=True)
