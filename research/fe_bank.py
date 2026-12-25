"""Candidate feature bank (own design). All inputs are records on or before Day 99; days relative to baseline."""
import numpy as np, pandas as pd, os
def _closest(df, day, col, lo=-30, hi=14):
    d = df[(df[day] >= lo) & (df[day] <= hi)][["USUBJID", day, col]].dropna(subset=[col]).assign(_k=lambda x: x[day].abs()).sort_values(["USUBJID", "_k"]).drop_duplicates("USUBJID")
    return d.set_index("USUBJID")[col].astype(float)
def _wmean(df, day, col, lo, hi): return df[(df[day] >= lo) & (df[day] <= hi)].groupby("USUBJID")[col].mean()
def _slope30(df, day, col):
    d = df[["USUBJID", day, col]].dropna(); g = d.groupby("USUBJID"); n = g.size(); sx, sy = g[day].sum(), g[col].sum()
    sxy = (d[day] * d[col]).groupby(d.USUBJID).sum(); sxx = (d[day] ** 2).groupby(d.USUBJID).sum(); den = n * sxx - sx ** 2
    return (30 * (n * sxy - sx * sy) / den.where((den > 0) & (n >= 2)))
def bank(DATA, split, ids, base_df):
    R = lambda n: pd.read_csv(os.path.join(DATA, split, n + ".csv")); F = {}; ix = pd.Index(ids)
    ec = R("ECOG"); e0 = _closest(ec, "ECOGDAY", "ECOG"); el = _wmean(ec, "ECOGDAY", "ECOG", 0, 28); lt = _wmean(ec, "ECOGDAY", "ECOG", 56, 99)
    g = pd.DataFrame({"ecog_base": e0, "ecog_early": el, "ecog_late": lt}); g["ecog_late_minus_base"] = g.ecog_late - g.ecog_base
    g["ecog_ge2_ever"] = (ec.groupby("USUBJID").ECOG.max() >= 2).astype(float); g["ecog_frac_ge1"] = (ec.ECOG >= 1).groupby(ec.USUBJID).mean(); F["G1_ecog_windows"] = g.reindex(ix)
    vs = R("VS"); vs["BMI"] = vs.WEIGHT / (vs.groupby("USUBJID").HEIGHT.transform("median") / 100) ** 2
    w0 = _closest(vs, "VSTESTDAY", "WEIGHT"); wl = _wmean(vs, "VSTESTDAY", "WEIGHT", 56, 99)
    g = pd.DataFrame({"bmi_base": _closest(vs, "VSTESTDAY", "BMI"), "wt_pct_change_late": 100 * (wl - w0) / w0, "wt_slope30": _slope30(vs, "VSTESTDAY", "WEIGHT")}); g["wt_loss5"] = (g.wt_pct_change_late <= -5).astype(float).where(g.wt_pct_change_late.notna()); F["G2_weight_bmi"] = g.reindex(ix)
    g = pd.DataFrame({"sysbp_base": _closest(vs, "VSTESTDAY", "SYSBP"), "diabp_base": _closest(vs, "VSTESTDAY", "DIABP"), "hr_base": _closest(vs, "VSTESTDAY", "HRTRATE")}); g["pulse_pressure"] = g.sysbp_base - g.diabp_base; F["G3_vitals_base"] = g.reindex(ix)
    q1, q2 = R("QS1"), R("QS2"); g = pd.DataFrame({f"qs_s{k}_base": _closest(q1, "QSDAY", f"SCORE{k}", -30, 28) for k in (1, 2, 3)}); 
    for k in (4, 5): g[f"qs_s{k}_base"] = _closest(q2, "QSDAY", f"SCORE{k}", -30, 28)
    g["qs_s1_change"] = _wmean(q1, "QSDAY", "SCORE1", 56, 99) - g.qs_s1_base; F["G4_qol_base_change"] = g.reindex(ix)
    ecg = R("ECG"); F["G5_ecg_base"] = pd.DataFrame({"qtcf_base": _closest(ecg, "ECGDAY", "QTCFTIME"), "ecg_hr_base": _closest(ecg, "ECGDAY", "EGHEARTRAT"), "rr_base": _closest(ecg, "ECGDAY", "RRINTERV")}).reindex(ix)
    b = base_df.set_index("USUBJID").reindex(ix); ml = [c for c in b if c.startswith("METALOC")]; med = R("PriorMED"); hp = pd.Series(ix.isin(med.USUBJID), index=ix).astype(float)
    g = pd.DataFrame(index=ix); g["n_metasites"] = b[ml].sum(axis=1); g["age_x_prior"] = b.AGEGROUP * hp; g["site4_x_ecog"] = b.METALOC4 * (e0.reindex(ix) >= 1).astype(float); g["grade34_x_rec2"] = b.HISTGRAD.isin([3, 4]).astype(float) * b.RECSTATUS2
    g["age_ge4"] = (b.AGEGROUP >= 4).astype(float); g["dx_gt5y"] = (-b.STAGEINITDAY > 1826).astype(float); g["n_therapies"] = b[[c for c in b if c.startswith("THERAPY")]].sum(axis=1); F["G6_interactions"] = g
    gm = med.assign(dur=med.PTMEDENDDAY - med.PTMEDSTARTDAY).groupby("USUBJID"); g = pd.DataFrame(index=ix)
    g["pm_dur_mean"] = gm.dur.mean(); g["pm_dur_max"] = gm.dur.max(); g["pm_n_with_response"] = med[med.PTMEDBRESP.isin([1, 2])].groupby("USUBJID").size(); g["pm_n_pd_response"] = med[med.PTMEDBRESP == 4].groupby("USUBJID").size()
    g["pm_n_dist_classes"] = med.groupby("USUBJID").PTMEDNAM.nunique(); gap = med.sort_values(["USUBJID", "PTMEDSTARTDAY"]).assign(gap=lambda x: x.PTMEDSTARTDAY - x.groupby("USUBJID").PTMEDENDDAY.shift()).groupby("USUBJID").gap.max(); g["pm_max_gap"] = gap
    g[["pm_n_with_response", "pm_n_pd_response", "pm_n_dist_classes"]] = g[["pm_n_with_response", "pm_n_pd_response", "pm_n_dist_classes"]].fillna(0); F["G7_prior_detail"] = g.reindex(ix)
    return F
