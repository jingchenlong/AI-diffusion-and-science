from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
cy=pd.read_parquet(root/'data/country_year.parquet')
old=pd.read_parquet(root/'reproduced/three_year_pairs.parquet')
groups=old.groupby(['c1','c2']).year.nunique()
fixed=set(groups[groups==17].index)
assert len(fixed)==1540
fixed_units={c for pair in fixed for c in pair}
rank22=cy[cy.year==2022].set_index('country_code').top10_frac
records=[]
def summarize(year,group,a,high_small=None):
    a=np.asarray(a)
    records.append(dict(year=year,group=group,pairs=len(a),higher=(a>1e-10).sum(),lower=(a< -1e-10).sum(),ties=(abs(a)<=1e-10).sum(),pct=100*(a>1e-10).mean(),mass=100*np.maximum(a,0).sum()/abs(a).sum()))

for year in range(2003,2026):
    t=cy.loc[cy.year==year,['country_code','n','app_rate','top10_frac']].copy()
    if year>2022:
        t['top10_frac']=t.country_code.map(rank22)
        t=t[t.country_code.isin(fixed_units)]
    t=t[(t.n>=500)&(t.top10_frac>=5)&t.app_rate.notna()].sort_values('country_code')
    i,j=np.triu_indices(len(t),1)
    x=t.iloc[i].reset_index(drop=True);y=t.iloc[j].reset_index(drop=True)
    valid=x.top10_frac!=y.top10_frac
    x=x[valid].reset_index(drop=True);y=y[valid].reset_index(drop=True)
    a=100*np.sign(x.top10_frac-y.top10_frac)*(x.app_rate-y.app_rate)
    f=np.array([pair in fixed for pair in zip(x.country_code,y.country_code)])
    assert f.sum()==1540,year
    summarize(year,'fixed contemporaneous' if year<=2022 else 'fixed 2022 rank',a[f])
    if year>2022:continue
    summarize(year,'current eligible',a)
    for name,mask in [('both >=2000',(x.n>=2000)&(y.n>=2000)),('both <2000',(x.n<2000)&(y.n<2000)),('mixed',(x.n>=2000)^(y.n>=2000))]:
        summarize(year,name,a[mask])
res=pd.DataFrame(records)
assert (res.higher+res.lower+res.ties==res.pairs).all()
res.to_csv(root/'reproduced/allocation_by_year.csv',index=False,encoding='utf-8-sig')
