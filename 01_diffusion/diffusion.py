"""Figure 1. Annual totals and country/region participation rates, 1990-2025.

Full counts count each paper once worldwide. Fractional counts split a paper
equally among its mapped countries/regions. Application and development may
overlap. The global participation and geographic concentration denominators
therefore come from separate panels.
"""
from pathlib import Path
import numpy as np
import pandas as pd

O=Path(__file__).resolve().parent/'reproduced';O.mkdir(exist_ok=True)
DATA=Path(__file__).resolve().parent/'data'
d=pd.read_parquet(DATA/'country_year.parquet').sort_values(['country_code','year'])
g=pd.read_parquet(DATA/'global_year.parquet').sort_values('year')
assert np.allclose(g.app_full+g.dev_full-g.both_full,g.ai_any_full)
assert np.allclose(g.app_only_full+g.dev_only_full+g.both_full,g.ai_any_full)
assert not d.country_code.isin(['HK','MO']).any()
ref=d.groupby('year')[['eligible_frac','app_frac','dev_frac']].sum()
for role in ['app','dev']:
 g[role+'_rate']=g[role+'_full']/g.eligible_full
 ref[role+'_global_rate']=ref[role+'_frac']/ref.eligible_frac
 d[role+'_rate']=d[role+'_frac']/d.eligible_frac
 d=d.merge(ref[[role+'_global_rate']],on='year',validate='many_to_one')
 d[role+'_relative']=d[role+'_rate']/d[role+'_global_rate']
 assert np.allclose((d[role+'_relative']*d.eligible_frac).groupby(d.year).sum()/d.groupby('year').eligible_frac.sum(),1)
recent=d[d.year>=2021].groupby('country_code')[['eligible_frac','app_frac','dev_frac']].sum()
for role in ['app','dev']:recent[role+'_rate']=recent[role+'_frac']/recent.eligible_frac
order=recent.eligible_frac.nlargest(40).index.tolist()
names=dict(d[['country_code','country_name']].drop_duplicates().itertuples(index=False,name=None))
names.update(CN='China',TW='Taiwan, China',US='United States',GB='United Kingdom',KR='South Korea',TR='Türkiye',CZ='Czechia')
concentration=[];ranks=[]
for year,p in d.groupby('year'):
 row={'year':int(year)}
 for role,col in [('app','app_frac'),('dev','dev_frac'),('all','eligible_frac')]:
  ranked=p.sort_values([col,'country_code'],ascending=[False,True]);v=ranked[col].to_numpy();total=v.sum()
  row[role+'_top10_share']=v[:10].sum()/total
  if year==2025:
   groups=[v[:1].sum(),v[1:5].sum(),v[5:10].sum(),v[10:].sum()]
   assert np.isclose(sum(groups),total)
   for group,value in zip(['Top 1','Ranks 2–5','Ranks 6–10','Other'],groups):ranks.append({'role':role,'rank_group':group,'fractional_papers':value,'share':value/total,'top1_code':ranked.iloc[0].country_code})
 concentration.append(row)
b=pd.DataFrame(concentration);rankdf=pd.DataFrame(ranks)
periods=[(2001,2005,'2001–05'),(2011,2015,'2011–15'),(2021,2025,'2021–25')]
pooled={};curve_data=[];gini=[]
for start,end,label in periods:
 p=d[d.year.between(start,end)].groupby('country_code')[['eligible_frac','app_frac','dev_frac']].sum()
 for role in ['app','dev']:
  p[role+'_rate']=p[role+'_frac']/p.eligible_frac
  p[role+'_relative']=p[role+'_rate']/(p[role+'_frac'].sum()/p.eligible_frac.sum())
  v=p.sort_values(role+'_rate');w=v.eligible_frac.to_numpy()/v.eligible_frac.sum();rate=v[role+'_rate'].to_numpy()
  x=np.r_[0,np.cumsum(w)];y=np.r_[0,np.cumsum(v[role+'_frac']/v[role+'_frac'].sum())]
  val=float(1-2*np.trapezoid(y,x));pair=float(np.sum(w[:,None]*w[None,:]*np.abs(rate[:,None]-rate[None,:]))/(2*np.sum(w*rate)))
  assert np.isclose(val,pair,atol=1e-10) and np.all(y<=x+1e-10)
  gini.append({'period':label,'start_year':start,'role':role,'publication_weighted_gini':val,'units':len(v)})
  for idx,(xx,yy) in enumerate(zip(x,y)):curve_data.append({'period':label,'role':role,'rank':idx,'cumulative_eligible_share':xx,'cumulative_ai_share':yy})
 pooled[start]=p
gi=pd.DataFrame(gini)
start=pooled[2001];end=pooled[2021]
chosen=[code for code in order[:12] if code in start.index and start.loc[code,'eligible_frac']>=500 and end.loc[code,'eligible_frac']>=500]
trajectory=[]
for code in chosen:
 r0=start.loc[code];r1=end.loc[code]
 trajectory.append({'country_code':code,'country_name':names[code],'app_start':r0.app_relative,'dev_start':r0.dev_relative,'app_end':r1.app_relative,'dev_end':r1.dev_relative,'eligible_start':r0.eligible_frac,'eligible_end':r1.eligible_frac})
tr=pd.DataFrame(trajectory)
for data,name in [(g,'A_年度比例与数量'),(b,'B_年度前十份额'),(rankdf,'B_2025排名分组份额'),(gi,'C_三期不平等指数'),(pd.DataFrame(curve_data),'C_累积份额'),(d,'DE_国家或地区年度数据'),(recent.reset_index(),'DE_2021_2025合并数据'),(tr,'F_相对位置变化')]:data.to_csv(O/(name+'.csv'),index=False,encoding='utf-8-sig')
