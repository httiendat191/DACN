"""Independently reconcile ward-level results with input population."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

d = Path(sys.argv[1])
w = pd.read_csv(Path(sys.argv[2]), dtype={'ma_xa':str}).set_index('ma_xa')
p = pd.read_parquet(d/'origins.parquet')
p.ma_xa = p.ma_xa.astype(str)
s = pd.read_parquet(d/'sites.parquet')
r = pd.read_csv(d/'summary.csv', dtype={'ma_xa':str})
print('gap quantiles',p.loc[p.node>=0,'gap_m'].quantile([.5,.9,.95]))
print(pd.crosstab(s.service,s.node<0))
print('duplicate origins',p.cell_id.duplicated().sum())
for k,b in [('park','total'),('school','age_05')]:
    for model in ['proxy','gate_unknown']:
        t=r.query('service==@k and model==@model').set_index('ma_xa')
        u=p.pivot_table(index='ma_xa',columns=k+'_'+model,values=b,aggfunc='sum')
        u=u.reindex(columns=['yes','no','unknown'],fill_value=0).fillna(0)
        np.testing.assert_allclose(u.sum(axis=1),w.loc[u.index,b],rtol=1e-7)
        u.loc['CITY']=u.sum()
        np.testing.assert_allclose(u,t.loc[u.index,u.columns],atol=1e-5,rtol=1e-7)
        print(k,model,len(u)-1,u.loc['CITY']/u.loc['CITY'].sum()*100)
    a=p[k+'_proxy']
    print(a.value_counts(),p.loc[p.node<0,b].sum(),p.loc[(a=='unknown')&(p.node>=0),b].sum())
    print('inconsistent',((a=='yes')&(p[k+'_gate_unknown']=='no')).sum())
    v=r.query('service==@k and model=="proxy" and ma_xa!="CITY"').set_index('ma_xa').join(w.ten_xa)
    v['coverage']=v.yes/v.total*100
    v['unmatched_weight']=p[b].where(p.node<0,0).groupby(p.ma_xa).sum()
    print(v.coverage.describe(),(v.yes==0).sum())
    print(v.nlargest(4,'coverage')[['ten_xa','coverage','total']],v.nlargest(3,'no')[['ten_xa','no','coverage']])
    v.to_csv(d/(k+'_wards.csv'),encoding='utf-8-sig')
