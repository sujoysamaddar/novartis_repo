"""Zero-training literature prior (own implementation). Weights are log hazard ratios as embedded by a public Kaggle notebook
(sources cited there: RIBANNA / RIBECCA / a multicentre CDK4/6i cohort). They are third-party claims and were NOT verified here."""
import numpy as np, pandas as pd, os
LIT_W = {"tfi_le_12m": 0.8066, "grade_3_4": 0.3680, "age_over_65": -0.4429, "pretreated_advanced": 0.8065, "dfi_ge_5y": -0.4308, "ecog_ge_1": 0.1739, "premenopausal": 0.1393, "bmi_minus_25": -0.0293}
def _read(data, split, name):
    p = os.path.join(data, split, f"{name}.csv"); return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame({"USUBJID": []})
def _near0(df, day, col):
    if df.empty or col not in df or day not in df: return pd.Series(dtype=float)
    d = df[["USUBJID", day, col]].dropna(subset=[col]).assign(_k=lambda x: x[day].abs()).sort_values(["USUBJID", "_k"]).drop_duplicates("USUBJID")
    return d.set_index("USUBJID")[col].astype(float)
def lit_factors(data, split):
    base = pd.read_csv(os.path.join(data, f"{split}.csv")).set_index("USUBJID"); ix = base.index; col = lambda c: base[c] if c in base else pd.Series(np.nan, index=ix)
    X = pd.DataFrame(index=ix); recurrent = col("STAGEINIT").fillna(8) < 8
    med = _read(data, split, "PriorMED")
    if {"PTMEDSET", "PTMEDENDDAY"} <= set(med.columns):
        adj = med[med.PTMEDSET.isin([1, 2]) & med.PTMEDENDDAY.notna()]; last_end = adj.groupby("USUBJID").PTMEDENDDAY.max().reindex(ix); other = set(med.loc[med.PTMEDSET == 3, "USUBJID"])
    else: last_end, other = pd.Series(np.nan, index=ix), set()
    X["tfi_le_12m"] = (recurrent & last_end.between(-365, 0)).astype(float); X["grade_3_4"] = col("HISTGRAD").isin([3, 4]).astype(float)
    X["age_over_65"] = col("AGEGROUP").map({1: 0, 2: 0, 3: 0.5, 4: 1, 5: 1}).fillna(0.5); X["pretreated_advanced"] = ix.isin(other).astype(float)
    X["dfi_ge_5y"] = (recurrent & (col("STAGEINITDAY") <= -1826)).astype(float)
    X["ecog_ge_1"] = (_near0(_read(data, split, "ECOG"), "ECOGDAY", "ECOG").reindex(ix) >= 1).astype(float)
    X["premenopausal"] = ((col("MENOSTAT") == 1) | (col("THERAPY5") == 1)).astype(float)
    vs = _read(data, split, "VS"); w = _near0(vs, "VSTESTDAY", "WEIGHT").reindex(ix); h = _near0(vs, "VSTESTDAY", "HEIGHT").reindex(ix)
    X["bmi_minus_25"] = (w / (h / 100) ** 2 - 25).clip(-10, 10).fillna(0); return X
def lit_score(data, split): X = lit_factors(data, split); return sum(LIT_W[k] * X[k] for k in LIT_W), X
