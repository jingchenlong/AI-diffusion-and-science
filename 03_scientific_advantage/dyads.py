"""Fit manuscript dyadic models using annual country/region aggregates.

A paper shared by K systems contributes 1/K to each. n is fractional eligible
output; top10_frac is fractional highly cited output (three-year citation
window). AI rates are fractions. Raw regression coefficients use 10 percentage
points of AI advantage; divide by 10 to obtain the units in Fig. 4.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from estimators import absorb, bh, codes, dyadic_estimate, fe_rank_bound, singleton_prune

HERE = Path(__file__).resolve().parent
OUT = HERE / 'reproduced'
OUT.mkdir(exist_ok=True)
annual = pd.read_parquet(HERE / 'data/country_year.parquet')
annual['log_papers'] = 100 * np.log(annual.n)
annual['log_top10'] = 100 * np.log(annual.top10_frac.where(annual.top10_frac > 0))
outcomes = {'hc_log_gap':'log_top10','hc_rate_gap':'top10_rate_pp',
            'paper_log_gap':'log_papers','paper_share_gap':'paper_share_pp'}
adjust = ['international_rate','text_coverage'] + [v for v in annual if v.startswith('field_')]
controls = ['app_mean','dev_mean','pair_mean_log_n','initial_gap'] + ['oriented_'+v for v in adjust]
indicators = ['A_adv','D_adv']
sides = ['A_higher','A_lower','D_higher','D_lower']

def make_pairs(h, outcome, mature=False):
    metric = outcomes[outcome]
    columns = ['country_code','year','n','top10_frac','ai','non_ai',metric]
    end = annual[columns].copy()
    end.year -= h
    panel = annual.merge(end,on=['country_code','year'],suffixes=('','_end'),validate='1:1')
    panel = panel[panel.year.between(2003,(2022 if outcome.startswith('hc') else 2025)-h)]
    panel = panel[(panel.n >= 500) & (panel.n_end >= 500)].copy()
    if mature:
        past = annual[['country_code','year','n','top10_frac',metric]].copy()
        past.year += 3
        panel = panel.merge(past,on=['year','country_code'],suffixes=('','_past'),validate='1:1')
        panel = panel[panel.n_past >= 500].copy()
    if outcome == 'hc_log_gap':
        initial_h = panel.top10_frac_past if mature else panel.top10_frac
        panel = panel[(initial_h >= 5) & (panel.top10_frac_end > 0)].copy()
    blocks = []
    initial = metric + ('_past' if mature else '')
    for year, group in panel.groupby('year'):
        group = group.sort_values('country_code').reset_index(drop=True)
        i,j = np.triu_indices(len(group),1)
        a,b = group.iloc[i].reset_index(drop=True),group.iloc[j].reset_index(drop=True)
        first = a[initial]-b[initial]
        last = a[metric+'_end']-b[metric+'_end']
        sign = np.sign(first)
        frame = pd.DataFrame({'c1':a.country_code,'c2':b.country_code,'year':year,
                              'initial_gap':abs(first),'gap_change':abs(last)-abs(first),
                              'H_signed':sign*(last-first),
                              'pair_mean_log_n':(np.log(a.n)+np.log(b.n))/2})
        frame['pair'] = frame.c1+'|'+frame.c2
        for r, term in [('app','A'),('dev','D')]:
            x,y = a[r+'_rate'],b[r+'_rate']
            frame[term+'_adv'] = 10*sign*(x-y)
            frame[r+'_mean'] = 5*(x+y)
        for col in adjust:
            frame['oriented_'+col] = sign*(a[col]-b[col])
        if outcome=='hc_log_gap' and not mature and h==3:
            def ai_component(z):
                c01 = z.ai+z.non_ai_end
                c10 = z.ai_end+z.non_ai
                return 50*(np.log(c10.where(c10>0)/z.top10_frac)
                           +np.log(z.top10_frac_end/c01.where(c01>0)))
            frame['AI_component'] = sign*(ai_component(a)-ai_component(b))
            frame['non_AI_component'] = frame.H_signed-frame.AI_component
        blocks.append(frame.loc[first.abs()>1e-10])
    f = pd.concat(blocks,ignore_index=True).dropna(subset=['gap_change']+controls+indicators)
    return singleton_prune(f,[['pair'],['year']])[0]

def fit(f, outcome, h, y, terms):
    groups = [codes(f,['pair']),codes(f,['year'])]
    ids = pd.Index(sorted(set(f.c1)|set(f.c2)))
    xcols = terms+controls
    values = absorb(f[[y]+xcols].to_numpy(),groups)[0]
    beta,cov,se,p,crit,extra,_ = dyadic_estimate(values[:,0],values[:,1:],ids.get_indexer(f.c1),
                                      ids.get_indexer(f.c2),groups[0],fe_rank_bound(groups))
    return [dict(outcome=outcome,horizon=h,variable=v,coef=beta[i],ci_low=beta[i]-crit*se[i],
                 ci_high=beta[i]+crit*se[i],p=p[i],n=len(f),countries=extra['countries'])
            for i,v in enumerate(terms)]

def export(rows,name,adjust_p=True):
    table = pd.DataFrame(rows)
    if adjust_p:
        table['q'] = bh(table.p)
    table.to_csv(OUT/(name+'.csv'),index=False)

if __name__=='__main__':
    main, split, timing, accounting = [],[],[],[]
    for h in [1,3]:
        for outcome in outcomes:
            f = make_pairs(h,outcome)
            main.extend(fit(f,outcome,h,'gap_change',indicators))
            if outcome != 'hc_log_gap':
                continue
            for term in ['A','D']:
                f[term+'_higher'] = f[term+'_adv'].clip(lower=0)
                f[term+'_lower'] = (-f[term+'_adv']).clip(lower=0)
            split.extend(fit(f,outcome,h,'gap_change',sides))
            if h==3:
                f['A_pp'] = 10*f.A_adv
                f['H_absolute'] = f.gap_change
                f[['c1','c2','pair','year','A_pp','initial_gap','H_signed','H_absolute']].to_parquet(
                    OUT/'three_year_pairs.parquet',index=False)
                match = f.dropna(subset=['AI_component','non_AI_component'])
                match = singleton_prune(match,[['pair'],['year']])[0]
                for y in ['H_signed','AI_component','non_AI_component']:
                    accounting.extend(fit(match,y,h,y,indicators))
        for outcome in ['hc_log_gap','hc_rate_gap']:
            timing.extend(fit(make_pairs(h,outcome,True),outcome,h,'gap_change',indicators))
    # All four primary outcomes reproduce the original 16-test BH family.
    export(main,'main')
    export(split,'sides')
    export(timing,'timing')
    export(accounting,'accounting',False)

