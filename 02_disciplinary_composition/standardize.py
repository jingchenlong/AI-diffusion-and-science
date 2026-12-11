"""Figures 2 and 3. Direct standardization to the 2021-2025 subfield mix.

Input rows are observed country/region-subfield-years in the three five-year
publication periods. eligible_frac, app_frac, dev_frac and both_frac are
fractional paper counts; both_frac counts papers carrying both AI roles.
"""
from pathlib import Path
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
O=here/'reproduced'
O.mkdir(exist_ok=True)
d=pd.read_parquet(here/'data/country_subfield_year.parquet')
KEY=[(2001,2005),(2011,2015),(2021,2025)]
V=['eligible_frac','app_frac','dev_frac']
names=d.set_index('country_code').country_name.to_dict()
def save(df, name):
    df.to_csv(O/name,index=False,encoding='utf-8-sig')

def pool(a,b,level='subfield_id'):
    return d[d.year.between(a,b)].groupby(['country_code',level],as_index=False)[V].sum()

def theil(n,a):
    n=np.asarray(n,float); a=np.asarray(a,float)
    assert (n>0).all() and (a>=-1e-8).all()
    if a.sum()==0:return np.nan
    ok=a>0
    return float(np.sum((a[ok]/a.sum())*np.log((a[ok]/n[ok])/(a.sum()/n.sum()))))

def gini(x,w):
    x=np.asarray(x,float);w=np.asarray(w,float);w=w/w.sum()
    order=np.argsort(x); xx=x[order]; ww=w[order]
    if np.dot(xx,ww)==0:return np.nan
    val=float(1-2*np.trapezoid(np.r_[0,np.cumsum(xx*ww)/np.dot(xx,ww)],np.r_[0,np.cumsum(ww)]))
    pair=np.sum(w[:,None]*w[None,:]*np.abs(x[:,None]-x[None,:]))/(2*np.dot(x,w))
    assert np.isclose(val,pair,atol=1e-10)
    return val

def eligible_countries(p,mincell=20):
    z=p.pivot(index='country_code',columns='field_id',values='eligible_frac')
    return set(z.index[(z.notna().all(axis=1)) & (z.min(axis=1)>=mincell) & (z.sum(axis=1)>=5000)])

def standardize(p,a,b,level,countries,fields,scenario,weighting='period_output',fixedw=None):
    countries=sorted(countries);fields=sorted(fields)
    z=p[p.country_code.isin(countries)&p[level].isin(fields)].copy()
    n=z.pivot(index='country_code',columns=level,values='eligible_frac').reindex(index=countries,columns=fields)
    assert n.notna().all().all() and (n>0).all().all()
    w=ref[level].reindex(fields);w=w/w.sum()
    nt=n.sum(axis=1)
    cw=nt/nt.sum() if fixedw is None else fixedw.reindex(countries)/fixedw.reindex(countries).sum()
    whole=p[p.country_code.isin(countries)].groupby('country_code').eligible_frac.sum()
    for role in ['app','dev']:
        aa=z.pivot(index='country_code',columns=level,values=role+'_frac').reindex(index=countries,columns=fields)
        r=aa/n;raw=aa.sum(axis=1)/nt;std=r.mul(w,axis=1).sum(axis=1)
        # Exact rate difference identity: standardizing replaces own composition with reference weights.
        assert np.allclose(std-raw,((w-n.div(nt,axis=0))*r).sum(axis=1),atol=1e-12)
        assert std.between(0,1).all()
        gr=gini(raw,cw);gs=gini(std,cw)
        tr=theil(cw,cw*raw);ts=theil(cw,cw*std)
        inequality.append(dict(start=a,end=b,scenario=scenario,level=level,role=role,countries=len(countries),disciplines=len(fields),country_weighting=weighting,eligible_fractional=nt.sum(),country_output_coverage=whole.sum()/p.eligible_frac.sum(),discipline_coverage_in_selected_countries=nt.sum()/whole.sum(),min_country_discipline_coverage=(nt/whole).min(),raw_gini=gr,standardized_gini=gs,gini_relative_reduction=1-gs/gr,raw_theil=tr,standardized_theil=ts,theil_relative_reduction=1-ts/tr,raw_weighted_mean=np.dot(raw,cw),standardized_weighted_mean=np.dot(std,cw)))
        for code in countries:
            records.append(dict(start=a,end=b,scenario=scenario,level=level,role=role,country_code=code,country_name=names[code],eligible_fractional=nt[code],ai_fractional=aa.loc[code].sum(),country_weight=cw[code],discipline_coverage=nt[code]/whole[code],raw_rate=raw[code],standardized_rate=std[code],change_percentage_points=100*(std[code]-raw[code]),raw_rank=raw.rank(ascending=False,method='min')[code],standardized_rank=std.rank(ascending=False,method='min')[code]))
recent_sub=pool(2021,2025)
ref={level:pool(2021,2025,level).groupby(level).eligible_frac.sum() for level in ['field_id','subfield_id']}
ref={k:v/v.sum() for k,v in ref.items()}
fieldp={(a,b):pool(a,b,'field_id') for a,b in KEY}
countrysets={k:eligible_countries(p) for k,p in fieldp.items()}
common=set.intersection(*countrysets.values())
recentcountries=countrysets[(2021,2025)]

records=[]; inequality=[]
z=recent_sub[recent_sub.country_code.isin(recentcountries)].pivot(index='country_code',columns='subfield_id',values='eligible_frac')
fields=z.columns[z.notna().all(axis=0)&(z>5).all(axis=0)]
standardize(recent_sub,2021,2025,'subfield_id',recentcountries,fields,'direct_common_subfields_mincell_gt_5')
subp={(a,b):pool(a,b) for a,b in KEY}
long_fields=set(ref['subfield_id'].index)
for p in subp.values():
    z=p[p.country_code.isin(common)].pivot(index='country_code',columns='subfield_id',values='eligible_frac')
    long_fields &= set(z.columns[z.notna().all(axis=0)&(z>5).all(axis=0)])
recent_long=subp[(2021,2025)]
recent_long=recent_long[recent_long.country_code.isin(common)&recent_long.subfield_id.isin(long_fields)]
long_country_weights=recent_long.groupby('country_code').eligible_frac.sum()
long_country_weights=long_country_weights/long_country_weights.sum()
for (a,b),p in subp.items():
    standardize(p,a,b,'subfield_id',common,long_fields,'direct_common_subfields_balanced_cohort','fixed_2021_2025_common_subfield_output',long_country_weights)

save(pd.DataFrame(records),'direct_standardization_country_results.csv')
save(pd.DataFrame(inequality),'direct_standardization_inequality.csv')

old=pd.DataFrame(records)
old=old[old.scenario.eq('direct_common_subfields_mincell_gt_5')]
codes=sorted(recentcountries)
q=ref['subfield_id'].reindex(fields)
q=q/q.sum()
d=d[d.year.between(2021,2025)].copy()
d['app_only_frac']=d.app_frac-d.both_frac
d['dev_only_frac']=d.dev_frac-d.both_frac
cols=['eligible_frac','app_frac','dev_frac','both_frac','app_only_frac','dev_only_frac']
p=d[d.country_code.isin(codes)&d.subfield_id.isin(fields)].groupby(['country_code','subfield_id'])[cols].sum()
n=p.eligible_frac.unstack().reindex(index=codes,columns=fields)
assert n.shape==(68,167) and n.notna().all().all() and (n>5).all().all()
assert np.allclose(p.app_frac,p.app_only_frac+p.both_frac)
assert np.allclose(p.dev_frac,p.dev_only_frac+p.both_frac)
names=d[['country_code','country_name']].drop_duplicates().set_index('country_code').country_name
out=pd.DataFrame(index=pd.Index(codes,name='country_code'))
out['country_name']=names.reindex(codes)
out.loc['TW','country_name']='Taiwan, China'
out.loc['CN','country_name']='China'
out['eligible_fractional']=n.sum(axis=1)
out['country_weight']=out.eligible_fractional/out.eligible_fractional.sum()
out['subfield_coverage']=out.eligible_fractional/d[d.country_code.isin(codes)].groupby('country_code').eligible_frac.sum()
means={}
for role in ['app','dev','both','app_only','dev_only']:
    a=p[role+'_frac'].unstack().reindex(index=codes,columns=fields)
    out[role+'_fractional']=a.sum(axis=1)
    out[role+'_raw_rate']=a.sum(axis=1)/n.sum(axis=1)
    out[role+'_standardized_rate']=(a/n).mul(q,axis=1).sum(axis=1)
    means[role]=float(np.dot(out[role+'_standardized_rate'],out.country_weight))
    out[role+'_relative']=out[role+'_standardized_rate']/means[role]
    if role in ['app','dev']:
        expected=old[old.role.eq(role)].set_index('country_code').reindex(codes)
        assert np.allclose(out[role+'_standardized_rate'],expected.standardized_rate,atol=1e-12,rtol=0)
        assert np.allclose(out.eligible_fractional,expected.eligible_fractional)
assert np.allclose(out.app_standardized_rate,out.app_only_standardized_rate+out.both_standardized_rate)
assert np.allclose(out.dev_standardized_rate,out.dev_only_standardized_rate+out.both_standardized_rate)

def positions(x,y):
    return np.select([(x>=1)&(y>=1),(x<1)&(y>=1),(x>=1)&(y<1)],['Both above benchmark','Application above only','Development above only'],default='Both below benchmark')
out['position_inclusive']=positions(out.dev_relative,out.app_relative)
out['position_exclusive']=positions(out.dev_only_relative,out.app_only_relative)

def corr(x,y,w=None):
    x=np.asarray(x);y=np.asarray(y)
    if w is None: w=np.ones(len(x))
    w=np.asarray(w);w=w/w.sum()
    x=x-np.dot(w,x);y=y-np.dot(w,y)
    return float(np.dot(w,x*y)/np.sqrt(np.dot(w,x*x)*np.dot(w,y*y)))

rows=[]
for definition,x,y in [('Inclusive','dev','app'),('Exclusive','dev_only','app_only')]:
    a,b=out[x+'_standardized_rate'],out[y+'_standardized_rate']
    rows.append(dict(sample='All 68',definition=definition,adjustment='Standardized',pearson=corr(a,b),spearman=corr(a.rank(),b.rank())))
pd.DataFrame(rows).to_csv(O/'correlations.csv',index=False)
out.reset_index().to_parquet(O/'country_positions.parquet',index=False)
