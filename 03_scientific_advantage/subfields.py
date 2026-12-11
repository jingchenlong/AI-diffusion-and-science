"""Figure 4d. Country-subfield-year estimation samples by cohort interval.

n and top10_frac are fractionally counted papers and highly cited papers.
ai denotes highly cited output classified as AI. The end count corresponds
to the publication cohort h years later, with the same citation window.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from estimators import absorb, codes, estimate, fe_rank_bound

HERE = Path(__file__).resolve().parent
OUT = HERE/'reproduced'
OUT.mkdir(exist_ok=True)
rows=[]
for h in [1,3]:
    f=pd.read_parquet(HERE/f'data/subfield_sample_h{h}.parquet')
    f['growth']=100*np.log(f.top10_frac_end/f.top10_frac)
    f['app_pp']=100*f.app_rate
    f['dev_pp']=100*f.dev_rate
    f['logH']=np.log(f.top10_frac)
    f['logN']=np.log(f.n)
    f['initial_ai_hc_share']=f.ai/f.top10_frac
    controls=['app_pp','dev_pp','international_rate','text_coverage','logH','logN']
    strata=[codes(f,['country_code','subfield_id']),codes(f,['year','subfield_id'])]
    country_year=codes(f,['country_code','year'])
    cluster=pd.factorize(f.country_code)[0]
    for spec in ['baseline','country_year_FE','country_year_FE_initial_AI_share']:
        groups=strata if spec=='baseline' else strata+[country_year]
        xs=controls+(['initial_ai_hc_share'] if spec.endswith('_share') else [])
        vals=absorb(f[['growth']+xs].to_numpy(),groups)[0]
        b,_,se,p,crit,*_=estimate(vals[:,0],vals[:,1:],cluster,fe_rank_bound(groups),np.ones(len(f)))
        for i,role in enumerate(['application','development']):
            rows.append(dict(h=h,spec=spec,role=role,outcome='H_signed',coef=b[i],
                lo=b[i]-crit*se[i],hi=b[i]+crit*se[i],p=p[i],n=len(f)))
pd.DataFrame(rows).to_csv(OUT/'fields.csv',index=False)

