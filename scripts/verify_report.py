"""Verify reported values against the v1 run folders specified in a JSON manifest."""
import argparse
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

def verify(root, paths):
    files = {k: root/v for k,v in paths.items()}
    def read(run,filename):
        return pd.read_csv(files[run]/filename)
    def source(filename):
        return (root/'thesis/Contents'/filename).read_text(encoding='utf8')
    def fmt(x,n):
        return f'{x:.{n}f}'.replace('.',',')
    def contains(s,*cells):
        row = ' & '.join(cells)
        assert row in s,row
    c6=source('06-ThucNghiemVaDanhGia.tex')
    wsl=source('06-HieuNangWSL.tex')
    appendix=(root/'thesis/Outro/ThucNghiem.tex').read_text(encoding='utf8')
    d=read('pipeline','sensitivity.csv')
    np.testing.assert_allclose(d.yes+d.no+d.unknown,d.total,atol=1e-6,rtol=0)
    for (cap,limit),part in d.groupby(['cap','limit']):
        rows = part.set_index('service')
        values=[fmt(rows.loc[k,col]/rows.loc[k,'total']*100,2)
                for k in ('park','school') for col in ('yes','unknown')]
        if cap==100:
            contains(c6,f'{limit:,}'.replace(',','.'),*values)
        if limit==500:
            contains(c6,str(cap),f'{part.missing_cells.iloc[0]:,}'.replace(',','.'),
                     str(rows.loc['park','missing_sites']),*values[:2],
                     str(rows.loc['school','missing_sites']),*values[2:])
    ref=read('graph','accessibility.csv')
    tab=read('pipeline','wards.csv')
    cols=['yes','no','unknown','total']
    def ordered(frame):
        return frame.sort_values(['service','ma_xa'])[cols].to_numpy()
    np.testing.assert_allclose(ordered(tab),ordered(ref[ref.limit_m==500]),atol=1e-6,rtol=0)
    assert len(tab)==338
    for k in ['park','school']:
        s=d[(d.cap==100)&(d.limit==500)&(d.service==k)].iloc[0]
        for f in cols:
            assert f'{s[f]:,.0f}'.replace(',','.') in c6
    if 'ward_codes' in files:
        wards=pd.read_csv(files['ward_codes'],dtype={'ma_xa':str})
    else:
        import geopandas as gp
        wards=gp.read_file(root/'data/processed/study_area.gpkg',layer='wards')
    assert len(wards)==wards.ma_xa.nunique()==168
    for ward in ['Bến Thành','Bình Tân','Dĩ An','Vũng Tàu']:
        sub=tab[tab.ma_xa==str(wards[wards.ten_xa==ward].ma_xa.iloc[0])].sort_values('service')
        assert len(sub)==2
        contains(c6,ward,*[fmt(x,2)+r'\%' for x in sub.yes/sub.total*100])
    snap=pd.read_parquet(files.get('snap_columns',files['snap']/'origins.parquet'),
                         columns=['vertex_m','edge_m','park_vertex','park_edge'])
    assert len(snap)==468877
    newly=(snap.vertex_m>100)&(snap.edge_m<=100)
    assert newly.sum()==21141
    for mask,counts in [(newly,(21049,92)),(~newly,(81,59))]:
        u=snap[mask & (snap.park_vertex=='unknown')].park_edge
        assert ((u=='no').sum(),(u=='yes').sum())==counts
    data=read('pipeline','times.csv')
    assert data.groupby('workers').rep.nunique().tolist()==[8,8]
    med=data[data.rep>0].groupby('workers').median()
    for key in ['read','pbf','network','project','split','route','aggregate']:
        contains(c6,*[fmt(x,3) for x in med[key]])
    for x in med.total:
        assert fmt(x,3) in c6
    parts=read('source','partitions.csv')
    assert len(parts)==264
    med=parts[parts.rep>0].groupby(['mode','kind','k']).seconds.median()*1000
    for mode,label in [('random','Ngẫu nhiên'),('morton','Morton'),('balanced','Chi phí theo bậc đỉnh'),('xy','Tọa độ $(x,y)$')]:
        contains(c6,label,*[fmt(v,1) for v in med.loc[mode]])
    scenarios=read('source','scenarios.csv')
    assert len(scenarios)==22 and len(read('source','gains.csv'))==1000
    for v in scenarios[scenarios.rep>0].groupby('p').seconds.agg(['min','max','median']).values.ravel():
        assert fmt(v,4) in c6, v
    hour=pd.read_csv(root/'documents/hourly_pilot.csv')
    assert len(hour)==96 and not hour.duplicated(['service','day','hour']).any()
    for row in hour.itertuples():
        h=row.hour
        w=row.day=='W'
        expected=(17+int(7<=h<17)+int(18<=h<23)+int((9<=h<17) if w else (8<=h<18))
                  if row.service=='park' else int(w)*(int(6<=h<18)+int(9<=h<17)))
        assert row.open==expected
    for (day,h),pair in hour.groupby(['day','hour']):
        if h in (8,9,18,23):
            contains(c6,f'{h:02d}',*[item for row in pair.sort_values('service').itertuples()
                    for item in (str(row.open),f'{row.reachable_weight:,.0f}'.replace(',','.'))])
    data=read('wsl','measurements.csv')
    assert len(data)==406 and (data.checks=='PASS').all()
    def four(group,column,n):
        return [fmt(group.set_index(['service','engine']).loc[(k,e),column],n)
                for k in ('park','school') for e in ('mp','spark')]
    for p,q in read('wsl','strong_scaling.csv').groupby('workers'):
        contains(wsl,f'$p={p}$',*four(q,'median_s',4))
    for limit,q in read('wsl','thresholds.csv').groupby('radius'):
        contains(wsl,f'{limit:,}'.replace(',','.'),*four(q,'speedup_vs_seq',2))
    for (k,limit),q in read('graph','benchmark.csv').groupby(['service','limit_m']):
        contains(appendix,f'{limit:,}'.replace(',','.'),f'{q.reached.iloc[0]:,}'.replace(',','.'),
                 *[fmt(q.set_index('engine').loc[e,'median_s'],4) for e in ('sequential','multiprocessing','spark')])
    for (k,limit),q in read('comparison','measure_comparison.csv').groupby(['workload','limit_m']):
        for os in ['win','linux']:
            contains(appendix,*[fmt(q.set_index('variant').loc[e+('_batch' if k=='batch' else ''),'median_'+os],4)
                                for e in ['seq','mp','spark']])
    aux=(root/'thesis/main.aux').read_text(encoding='utf8')
    used=list(dict.fromkeys(k for group in re.findall(r'\\citation\{(.+?)\}',aux) for k in group.split(',')))
    assert used==re.findall(r'\\bibcite\{(.+?)\}',aux)
    print('PASS',len(used),'references in citation order; city and ward totals, thresholds, snapping, hourly sample, timings and speedups verified.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    args=parser.parse_args()
    verify(Path(__file__).resolve().parents[1],json.loads(args.manifest.read_text(encoding='utf-8-sig')))

