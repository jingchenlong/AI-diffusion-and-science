"""Descriptive accounting of changes in three-year bilateral catch-up."""
from pathlib import Path
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent / "reproduced"
file = out / "three_year_pairs.parquet"
d = pd.read_parquet(file)
assert not d.duplicated(["pair", "year"]).any()
d = d[d.groupby("pair").year.transform("nunique") == 17].copy()
assert d.pair.nunique() == 1540 and set(d.year) == set(range(2003, 2020))
d = d[d.year.le(2007) | d.year.ge(2015)].copy()
d["period"] = np.where(d.year <= 2007, "2003-07", "2015-19")
assert d.A_pp.abs().min() > 1e-10
d["high"] = d.A_pp > 0
d["catchup"] = -d.H_signed
d["abs_narrowing"] = -d.H_absolute
d["lower_grew_faster_pct"] = 100 * (d.catchup > 0)
d["gap_quintile"] = pd.qcut(d.initial_gap, 5, labels=False)
d["pooled"] = 0
assert d.groupby("period").size().eq(7700).all()

def decompose(data, by, outcome):
    g = data.groupby(["period", by, "high"])[outcome].agg(["size","mean"])
    count = g["size"].groupby(level=[0, 1]).sum()
    v = (count / count.groupby(level=0).transform("sum")).unstack(0)
    w = (g["size"] / g["size"].groupby(level=[0,1]).transform("sum")).unstack(0)
    m = g["mean"].unstack(0)
    gmeans = (w*m).groupby(level=0).sum()
    a, b = (v*gmeans).sum().to_numpy()
    gap_mix = (v.diff(axis=1).iloc[:,1]*gmeans.mean(axis=1)).sum()
    allocation = ((w.diff(axis=1).iloc[:,1]*m.mean(axis=1)).groupby(level=0).sum()*v.mean(axis=1)).sum()
    within = ((m.diff(axis=1).iloc[:,1]*w.mean(axis=1)).groupby(level=0).sum()*v.mean(axis=1)).sum()
    assert np.isclose(b-a, gap_mix+allocation+within)
    return dict(outcome=outcome, stratification=by, early=a, late=b, change=b-a,
                initial_gap_composition=gap_mix, advantage_holder_composition=allocation, within_group=within)

result = [decompose(d, by, outcome) for by in ["pooled","gap_quintile"]
          for outcome in ["catchup","abs_narrowing","lower_grew_faster_pct"]]
pd.DataFrame(result).to_csv(out/"decomposition.csv",index=False,encoding="utf-8-sig")
d.groupby(["period","high"]).agg(n=("year","size"),catchup=("catchup","mean"),
    abs_narrowing=("abs_narrowing","mean"),lower_grew_faster_pct=("lower_grew_faster_pct","mean"),
    mean_initial_gap=("initial_gap","mean")).to_csv(out/"group_means.csv",encoding="utf-8-sig")
