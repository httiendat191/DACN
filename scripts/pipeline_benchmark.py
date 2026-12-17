"""Benchmark the v1 OSM-ID pipeline; timings end at ward-level aggregation."""
from pathlib import Path
from time import perf_counter as now
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import argparse, json, os, platform
from osm_way_refs import fields, read_ways

def set_wanted(keys):
    global wanted
    wanted = keys

def scan(job):
    path, start, end = job
    return list(read_ways(path, wanted, start, end))

def blocks(path, count):
    offsets = []
    with path.open('rb') as f:
        while prefix := f.read(4):
            offsets.append(f.tell()-4)
            header = dict(fields(f.read(int.from_bytes(prefix, "big"))))
            f.seek(header[3], 1)
        size = f.tell()
    boundaries = offsets[::max(1,len(offsets)//count)] + [size]
    return [(path,a,b) for a,b in zip(boundaries,boundaries[1:])]

def fetch(path, keys, p):
    if p == 1:
        return list(read_ways(path,keys))
    with ProcessPoolExecutor(p,initializer=set_wanted,initargs=(keys,)) as pool:
        return [item for part in pool.map(scan,blocks(path,16*p)) for item in part]

def project_mt(xy,edges,points,cap,p):
    import shapely as sh
    import numpy as np
    lines = sh.linestrings(xy[edges])
    tree = sh.STRtree(lines)
    def query(chunk):
        (i,j),_ = tree.query_nearest(chunk,max_distance=cap,return_distance=True)
        chosen = np.full(len(chunk),len(lines),dtype=np.int64)
        np.minimum.at(chosen,i,j)
        ok = chosen < len(lines)
        chosen[~ok] = -1
        gap,pos = np.full(len(chunk),np.inf),np.full(len(chunk),np.nan)
        selected = lines[chosen[ok]]
        gap[ok] = sh.distance(chunk[ok],selected)
        pos[ok] = sh.line_locate_point(selected,chunk[ok])
        return chosen,gap,pos
    with ThreadPoolExecutor(p) as pool:
        return tuple(np.concatenate(v) for v in zip(*pool.map(query,np.array_split(points,32))))

def run(a,p,rep):
    import geopandas as gp
    import pandas as pd
    import numpy as np
    from osm_routing import network
    from edge_snap import split,project
    from chapter05 import nearby,summarize
    from routing5 import search,classify
    times = dict(workers=p,rep=rep)
    start = prev = now()
    def lap(name):
        nonlocal prev
        t = now()
        times[name] = t-prev
        prev = t
    roads = gp.read_file(a.data/'walk.gpkg',layer='walk_candidates',columns=['osm_key','oneway:foot'])
    pop = gp.read_parquet(a.data/'population.parquet')
    pop = pop[pop.total>0].reset_index(drop=True)
    sites = gp.read_parquet(a.services).reset_index(drop=True)
    if any(x.crs.to_epsg()!=32648 for x in [roads,pop,sites]) or (len(pop),len(sites))!=(468877,1887):
        raise ValueError("Expected UTM v1 data")
    keys = {int(k[1:]) for k in roads.osm_key}
    lap('read')
    ways = fetch(a.pbf,keys,p)
    lap('pbf')
    osm,xy,edges = network(roads,ways)
    lap('network')
    points = np.r_[pop.geometry.to_numpy(),sites.geometry.to_numpy()]
    chosen,gap,pos = project(xy,edges,points,100) if p==1 else project_mt(xy,edges,points,100,p)
    lap('project')
    def connect(c,g):
        ids,graph = split(xy,edges,c,pos)
        for frame,sl in [(pop,slice(len(pop))),(sites,slice(len(pop),None))]:
            frame['node'],frame['gap_m'] = ids[sl],g[sl]
        return graph
    csr = connect(chosen,gap)
    lap('split')
    groups = [('park','total'),('school','age_05')]
    def route(limit):
        res = {}
        for kind,_ in groups:
            sub = sites[sites.service==kind]
            res[kind] = search(csr,zip(sub.node,sub.gap_m),limit)
        return res
    def aggregate(res,limit):
        tables = []
        for kind,weight in groups:
            sub = sites[sites.service==kind]
            unknown = nearby(pop,sub.geometry[sub.node<0].array,limit)
            labels = classify(pop,res[kind],limit,unknown)
            tables.append(summarize(pop,labels,weight,kind,'osm_edge').assign(
                missing_sites=sum(sub.node<0),missing_cells=sum(pop.node<0)))
        return pd.concat(tables)
    best = route(500)
    lap('route')
    result = aggregate(best,500)
    lap('aggregate')
    times['total'] = prev-start
    print(times,flush=True)
    for kind in best:
        d = np.full(len(csr[0])-1,np.inf)
        d[list(best[kind])] = list(best[kind].values())
        np.testing.assert_allclose(d,np.load(a.reference/(kind+'_500.npy')),atol=1e-8,rtol=0)
    if p==1 and rep==0:
        result.to_csv(a.out/'wards.csv',index=False)
        cases = []
        for cap in (100,50,200):
            if cap != 100:
                chosen,gap,pos = project(xy,edges,points,cap)
                csr = connect(chosen,gap)
            for limit in ((300,400,500,800,1000) if cap==100 else (500,)):
                tab = aggregate(route(limit),limit)
                cases.append(tab[tab.ma_xa=='CITY'].assign(cap=cap,limit=limit))
        pd.concat(cases).to_csv(a.out/'sensitivity.csv',index=False)
    else:
        pd.testing.assert_frame_equal(result.reset_index(drop=True),pd.read_csv(a.out/'wards.csv'),atol=1e-6,rtol=0)
    return times

if __name__=='__main__':
    import psutil, pandas as pd
    from importlib.metadata import version
    parser = argparse.ArgumentParser()
    for arg in ('data','services','pbf','reference','out'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--repeat',type=int,default=7)
    a = parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    meta = dict(args=vars(a),cpu=platform.processor(),logical=os.cpu_count(),physical=psutil.cpu_count(False),
                ram=psutil.virtual_memory().total,platform=platform.platform(),python=platform.python_version(),
                versions={k:version(k) for k in ['shapely','numpy','pandas','geopandas']})
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            meta['cpu']=winreg.QueryValueEx(key,'ProcessorNameString')[0]
    (a.out/'environment.json').write_text(json.dumps(meta,default=str,indent=2))
    rows=[]
    for rep in range(a.repeat+1):
        for p in ((1,4) if rep%2==0 else (4,1)):
            rows.append(run(a,p,rep))
            pd.DataFrame(rows).to_csv(a.out/'times.csv',index=False)
    print('PASS',flush=True)
