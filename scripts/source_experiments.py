"""Routing experiments on immutable OSM-ID benchmark arrays."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import argparse, json, os, platform
import numpy as np
import pandas as pd
from parallel5 import partitions, load_graph
from routing5 import search
from routing_workers import distributed, cached


def morton(x,y):
    codes = np.zeros(len(x),dtype=np.int64)
    for axis,coord in enumerate([x,y]):
        v = np.floor(coord).astype('int64')
        v -= v.min()
        for bit in range(int(v.max()).bit_length()):
            codes |= ((v>>bit)&1) << (2*bit+axis)
    return codes


def groups(sites,k,method,ptr):
    if method in ('xy','morton'):
        x,y = sites.geometry.x.to_numpy(),sites.geometry.y.to_numpy()
        order = np.lexsort((y,x)) if method=='xy' else np.argsort(morton(x,y),kind='stable')
        sites = sites.iloc[order]
        seeds = list(zip(sites.node,sites.gap_m))
        return [[seeds[i] for i in idx] for idx in np.array_split(np.arange(len(seeds)),k)]
    return partitions(list(zip(sites.node,sites.gap_m)),k,method,ptr)


def load_targets(folder):
    from collections import defaultdict
    global targets
    targets = defaultdict(list)
    data = pd.read_parquet(folder/'origins.parquet',columns=['node','gap_m','total','park_500'])
    for row in data[(data.park_500=='no') & (data.node>=0)].itertuples():
        targets[row.node].append((row.gap_m,row.total))
    cached(folder)


def scenario(job):
    folder,v = job
    d = search(cached(folder),[(v,0.)],500)
    return sum(w for node,dist in d.items() for gap,w in targets.get(node,()) if gap+dist <= 500)


def run(folder,out):
    import geopandas as gp
    import psutil
    out.mkdir(parents=True,exist_ok=False)
    meta = dict(reference=folder.name,platform=platform.platform(),python=platform.python_version(),
                cpu=platform.processor(),logical=os.cpu_count(),physical=psutil.cpu_count(False),
                workers=4,seed=42,ram=psutil.virtual_memory().total)
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            meta['cpu']=winreg.QueryValueEx(key,'ProcessorNameString')[0]
    (out/'environment.json').write_text(json.dumps(meta,indent=2))
    sites=gp.read_parquet(folder/'sites.parquet')
    ptr=load_graph(folder)[0]
    rows=[]
    rng=np.random.default_rng(42)
    with ProcessPoolExecutor(4) as pool:
        for kind in ['park','school']:
            sites_k=sites[(sites.node>=0)&(sites.service==kind)]
            ref=np.load(folder/(kind+'_500.npy'))
            settings=[(mode,k) for mode in ['xy','random','morton','balanced'] for k in (4,8,16)]
            for rep in range(11):
                rng.shuffle(settings)
                for mode,k in settings:
                    start=perf_counter()
                    chunks=groups(sites_k,k,mode,ptr)
                    dist,n,workers=distributed([(folder,c,500) for c in chunks],len(ref),pool)
                    elapsed=perf_counter()-start
                    np.testing.assert_allclose(dist,ref,rtol=0,atol=1e-8)
                    rows.append([kind,mode,k,rep,elapsed,n,workers])
                print(kind,rep,flush=True)
    pd.DataFrame(rows,columns=['kind','mode','k','rep','seconds','vertices','pids']).to_csv(out/'partitions.csv',index=False)
    load_targets(folder)
    ids=np.random.default_rng(42).choice(sorted(targets),1000,replace=False)
    jobs=[(folder,int(v)) for v in ids]
    cases=[]
    with ProcessPoolExecutor(4,initializer=load_targets,initargs=(folder,)) as pool:
        for rep in range(11):
            for p in ((1,4) if rep%2==0 else (4,1)):
                start=perf_counter()
                gains=list(map(scenario,jobs)) if p==1 else list(pool.map(scenario,jobs,chunksize=10))
                elapsed=perf_counter()-start
                if rep==0 and p==1:
                    ref=gains
                    pd.DataFrame(dict(node=ids,gain=gains)).to_csv(out/'gains.csv',index=False)
                np.testing.assert_allclose(gains,ref,rtol=0,atol=1e-8)
                cases.append([p,rep,elapsed])
    pd.DataFrame(cases,columns=['p','rep','seconds']).to_csv(out/'scenarios.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    run(**vars(parser.parse_args()))
