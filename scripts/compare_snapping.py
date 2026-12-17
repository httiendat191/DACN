"""Compare vertex vs edge projections on the same saved graph and service proxies."""
import argparse
import json
import platform
from datetime import datetime
from pathlib import Path
import geopandas as gp
import numpy as np
import pandas as pd
import shapely as sh
from chapter05 import nearby, summarize
from routing5 import search, classify
from edge_snap import segments,project,split,self_test
from local_sedona import verify


def compare(run, out):
    self_test()
    meta = json.loads((run/'run.json').read_text())
    cap,limit = meta['args']['snap'],meta['args']['limit']
    if meta['checks']!='PASS' or (cap,limit)!=(100,500):
        raise ValueError('Expected successful baseline at 100/500 m')
    print('Reading baseline',run,flush=True)
    xy = pd.read_parquet(run/'nodes.parquet')[['x','y']].to_numpy()
    csr = tuple(np.load(run/(key+'.npy'),mmap_mode='r') for key in ('ptr','dst','weight'))
    edges = segments(xy,csr)
    pop,sites = [gp.read_parquet(run/(k+'.parquet')).reset_index(drop=True) for k in ('origins','sites')]
    if any(x.crs.to_epsg()!=32648 for x in (pop,sites)):
        raise ValueError('Expected UTM 48N')
    points = np.concatenate([pop.geometry.to_numpy(),sites.geometry.to_numpy()])
    print('Projecting onto road segments',flush=True)
    chosen,gap,pos = project(xy,edges,points,cap)
    old = np.r_[pop.gap_m,sites.gap_m]
    if (gap>old+1e-6).any():
        raise ValueError('Edge distance exceeds nearest vertex distance')
    rng = np.random.default_rng(42)
    samples = []
    for region in (np.arange(len(pop)),np.arange(len(pop),len(points))):
        ok = region[chosen[region]>=0]
        for i in rng.choice(ok,min(128,len(ok)),replace=False):
            samples.append(tuple(map(float,[points[i].x,points[i].y,*xy[edges[chosen[i]]].ravel(),gap[i]])))
    print('Checking Spark workers and Sedona distances',flush=True)
    info = verify(samples)
    ids,aug = split(xy,edges,chosen,pos)
    result = pop[['cell_id','ma_xa','total','age_05','geometry']].copy()
    destinations = sites[['osm_key','service','geometry']].copy()
    for frame,sl in [(result,slice(None,len(pop))),(destinations,slice(len(pop),None))]:
        frame['vertex_m'] = old[sl]
        frame['edge_m'] = gap[sl]
        frame['offset_m'] = pos[sl]
        for j,key in enumerate(['start_node','end_node']):
            frame[key] = np.where(chosen[sl]>=0,edges[chosen[sl],j],-1)
    tables,changes = [],[]
    for method,network in [('vertex',csr),('edge',aug)]:
        if method=='edge':
            pop['node'],sites['node'] = ids[:len(pop)],ids[len(pop):]
            pop['gap_m'],sites['gap_m'] = gap[:len(pop)],gap[len(pop):]
        for kind,weight in [('park','total'),('school','age_05')]:
            print(method,kind,flush=True)
            sub = sites[sites.service==kind]
            best = search(network,zip(sub.node,sub.gap_m),limit)
            uncertain = nearby(pop,sub.geometry[sub.node<0].array,limit)
            labels = classify(pop,best,limit,uncertain)
            if method=='vertex':
                np.testing.assert_array_equal(labels,pop[kind+'_proxy'])
            result[kind+'_'+method] = labels
            dist = pop.node.map(best)+pop.gap_m
            result[kind+'_'+method+'_m'] = dist.where(dist<=limit)
            tab = summarize(pop,labels,weight,kind,method)
            tab['coverage_pct'] = 100*tab.yes/tab.total.replace(0,np.nan)
            tab['unmatched_sites'] = int((sub.node<0).sum())
            tab['unmatched_cells'] = int((pop.node<0).sum())
            tab.loc[tab.ma_xa!='CITY',['unmatched_sites','unmatched_cells']] = np.nan
            tables.append(tab)
            if method=='edge':
                changes.append(result.groupby([kind+'_vertex',kind+'_edge'])[weight]
                    .agg(['size','sum']).rename_axis(['vertex','edge']).reset_index().assign(service=kind))
    summary = pd.concat(tables)
    city = summary[summary.ma_xa=='CITY']
    out.mkdir(parents=True)
    for filename,table in [('summary',summary),('city',city),('transitions',pd.concat(changes))]:
        table.to_csv(out/(filename+'.csv'),encoding='utf-8-sig',index=False)
    result.to_parquet(out/'origins.parquet',index=False)
    destinations.to_parquet(out/'services.parquet',index=False)
    info.update(baseline=run.name,python=platform.python_version(),snap_m=cap,limit_m=limit,
                samples_seed=42,checks='PASS')
    (out/'checks.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print(city.to_string(index=False))
    print('PASS',out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[1]/'data/processed')
    parser.add_argument('--run',type=Path)
    args=parser.parse_args()
    run=args.run or max(f.parent for f in (args.data/'pedestrian_routing').glob('*/run.json')
                         if json.loads(f.read_text())['checks']=='PASS')
    compare(run,args.data/'snapping_comparison'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
