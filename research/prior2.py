"""Extra prior-therapy timing features (own design). Days are relative to baseline (negative = before)."""
import numpy as np, pandas as pd
def merged_days(starts, ends, lo, hi):
    iv = sorted([(max(s, lo), min(e, hi)) for s, e in zip(starts, ends) if e > lo and s < hi and e > s]); tot = 0; cur = None
    for s, e in iv:
        if cur is None: cur = [s, e]
        elif s <= cur[1] + 1: cur[1] = max(cur[1], e)
        else: tot += cur[1] - cur[0]; cur = [s, e]
    return tot + (cur[1] - cur[0] if cur else 0)
def prior_extra(DATA, split, ids):
    out = pd.DataFrame(index=ids)
    d = pd.read_csv(f"{DATA}/{split}/PriorMED.csv")
    if len(d):
        d = d.copy(); d["end_known"] = d.PTMEDENDDAY.notna(); g = d.groupby("USUBJID")
        out["pm_end_max"] = g.PTMEDENDDAY.max(); out["pm_end_min"] = g.PTMEDENDDAY.min(); out["pm_tfi"] = -out.pm_end_max
        out["pm_open"] = g.end_known.apply(lambda s: float((~s).sum()))
        for w in (365, 730, 1825):
            out[f"pm_ended_{w}"] = d[d.PTMEDENDDAY >= -w].groupby("USUBJID").size()
        last = d.sort_values(["USUBJID", "PTMEDSTARTDAY"]).groupby("USUBJID").tail(1).set_index("USUBJID")
        out["pm_last_dur"] = last.PTMEDENDDAY - last.PTMEDSTARTDAY; out["pm_last_set"] = last.PTMEDSET; out["pm_last_resp"] = last.PTMEDBRESP; out["pm_last_reas"] = last.PTMEDREAS
        for k in (1, 2, 3): out[f"pm_set{k}"] = d[d.PTMEDSET == k].groupby("USUBJID").size()
        out["pm_first_start"] = g.PTMEDSTARTDAY.min(); out["pm_span"] = g.PTMEDSTARTDAY.max() - g.PTMEDSTARTDAY.min()
        cov = {}
        for u, x in d.groupby("USUBJID"):
            e = x.PTMEDENDDAY.fillna(99).clip(upper=99).values; cov[u] = merged_days(x.PTMEDSTARTDAY.values, e, -1825, 99)
        out["pm_cov_1825"] = pd.Series(cov)
    r = pd.read_csv(f"{DATA}/{split}/PriorRAD.csv")
    if len(r): out["rad_since"] = -r.groupby("USUBJID").RADIOENDDAY.max()
    s = pd.read_csv(f"{DATA}/{split}/PriorSUR.csv")
    if len(s): out["sur_since"] = -s.groupby("USUBJID").SURGERYDAY.max()
    cnt = [c for c in out if c.startswith(("pm_ended", "pm_set", "pm_open"))]; out[cnt] = out[cnt].fillna(0)
    return out.reindex(ids)
