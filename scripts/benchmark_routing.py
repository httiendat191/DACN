"""Compare local routing engines on an identical OSM-ID network."""
import argparse
import hashlib
import json
import os
import platform
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
import psutil
from routing5 import search
from routing_workers import distributed
from chapter05 import nearby,summarize
from osm_routing import prepare
from edge_snap import self_test
from local_sedona import start


def memory(stop,peak):
    root=psutil.Process()
    while True:
        total=0
        for proc in [root,*root.children(recursive=True)]:
            try:
                total+=proc.memory_info().rss
            except psutil.Error:
                pass
        peak[0]=max(peak[0],total)
        if stop.wait(.1):
            return


def sequential(csr,seeds,limit):
    best=search(csr,seeds,limit)
    distances=np.full(len(csr[0])-1,np.inf)
    distances[np.fromiter(best,np.int64)]=np.fromiter(best.values(),float)
    return distances,len(best),1


def benchmark(p,s,csr,out,workers,repeats,limits,meta):
    for name,x in zip(('ptr','dst','weight'),csr):
        np.save(out/(name+'.npy'),x)
    groups={}
    for kind in ('park','school'):
        sub=s[(s.service==kind)&(s.node>=0)]
        sub=sub.iloc[np.lexsort((sub.geometry.y,sub.geometry.x))]
        seeds=list(zip(sub.node,sub.gap_m))
        if not seeds:
            raise ValueError('Missing sources for '+kind)
        groups[kind]=seeds
    meta.update(workers=workers,repeats=repeats,limits=limits,snap_m=100,
                python=platform.python_version(),system=platform.platform(),cpu=platform.processor(),
                physical=psutil.cpu_count(False),logical=psutil.cpu_count(),ram_bytes=psutil.virtual_memory().total,
                versions={k:version(k) for k in ['numpy','pandas','geopandas','shapely','pyspark','apache-sedona','psutil']})
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            meta['cpu']=winreg.QueryValueEx(key,'ProcessorNameString')[0]
    os.environ['PYTHONPATH']=os.pathsep.join([str(Path(__file__).resolve().parent),os.environ.get('PYTHONPATH','')])
    rows,tables=[],[]
    for name in ('sequential','multiprocessing','spark'):
        print('Starting',name,flush=True)
        begin=time.perf_counter()
        pool=spark=engine=None
        if name=='multiprocessing':
            pool=engine=ProcessPoolExecutor(max_workers=workers)
        if name=='spark':
            spark=start(workers,reuse=True)
            engine=spark.sparkContext
            meta['java']=engine._jvm.java.lang.System.getProperty('java.version')
            meta['master']=engine.master
        meta[name+'_init_s']=time.perf_counter()-begin
        try:
            for limit in limits:
                for kind,seeds in groups.items():
                    jobs=[(out,[seeds[i] for i in chunk],limit) for chunk in
                          np.array_split(np.arange(len(seeds)),2*workers) if len(chunk)]
                    ref=out/f'{kind}_{limit}.npy'
                    for rep in range(repeats+1):
                        peak=[0]
                        stop=threading.Event()
                        monitor=threading.Thread(target=memory,args=(stop,peak),daemon=True)
                        monitor.start()
                        begin=time.perf_counter()
                        try:
                            if engine is None:
                                dist,work,pids=sequential(csr,seeds,limit)
                            else:
                                dist,work,pids=distributed(jobs,len(csr[0])-1,engine)
                            elapsed=time.perf_counter()-begin
                        finally:
                            stop.set()
                            monitor.join()
                        if name=='sequential' and rep==0:
                            np.save(ref,dist)
                        expected=np.load(ref,mmap_mode='r')
                        np.testing.assert_allclose(dist,expected,atol=1e-8,rtol=0,equal_nan=False)
                        idx=p.node.to_numpy()
                        gap=p.gap_m.to_numpy()
                        yes=(idx>=0)&(dist[idx]+gap<=limit)
                        np.testing.assert_array_equal(yes,(idx>=0)&(expected[idx]+gap<=limit))
                        if name=='sequential' and rep==0:
                            missing=s[(s.service==kind)&(s.node<0)]
                            unknown=(idx<0)|nearby(p,missing.geometry.array,limit)
                            labels=np.where(yes,'yes',np.where(unknown,'unknown','no'))
                            p[f'{kind}_{limit}']=labels
                            weight='total' if kind=='park' else 'age_05'
                            tables.append(summarize(p,labels,weight,kind,'osm_edge').assign(limit_m=limit))
                        rows.append(dict(engine=name,service=kind,limit_m=limit,iteration=rep,
                            seconds=elapsed,peak_tree_rss_mib=peak[0]/2**20,worker_pids=pids,
                            tasks=len(jobs) if engine is not None else 1,partial_vertices=work,
                            reached=int(np.isfinite(dist).sum()),checks='PASS'))
                        print(name,kind,limit,'warmup' if not rep else rep,round(elapsed,3),'s',flush=True)
                        pd.DataFrame(rows).to_csv(out/'measurements.csv',index=False)
        finally:
            if pool is not None:
                pool.shutdown()
            if spark is not None:
                spark.stop()
    p.to_parquet(out/'origins.parquet',index=False)
    pd.concat(tables).to_csv(out/'accessibility.csv',index=False)
    raw=pd.DataFrame(rows)
    stat=raw[raw.iteration>0].groupby(['service','limit_m','engine']).agg(
        median_s=('seconds','median'),min_s=('seconds','min'),max_s=('seconds','max'),
        max_tree_rss_mib=('peak_tree_rss_mib','max'),partial_vertices=('partial_vertices','max'),
        reached=('reached','max')).reset_index()
    stat=stat.merge(stat[stat.engine=='sequential'][['service','limit_m','median_s']].rename(
        columns={'median_s':'baseline_s'}),on=['service','limit_m'])
    stat['speedup']=stat.baseline_s/stat.median_s
    stat['efficiency']=stat.speedup/np.where(stat.engine=='sequential',1,workers)
    stat['work_ratio']=stat.partial_vertices/stat.reached
    stat.to_csv(out/'benchmark.csv',index=False)
    meta['checks']='PASS'
    (out/'run.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print(stat[['service','limit_m','engine','median_s','speedup']].to_string(index=False))
    print('PASS',out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[1]/'data')
    parser.add_argument('--pbf',type=Path)
    parser.add_argument('--services',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--limits',type=int,nargs='+',default=[500,300,800,1000])
    args=parser.parse_args()
    if not 1<=args.workers<=61 or args.repeats<1 or min(args.limits)<=0:
        parser.error('Invalid worker count, repetitions or limits')
    data=args.data.resolve()
    files=list((data/'raw/osm').glob('*.osm.pbf'))
    if not args.pbf and len(files)!=1:
        parser.error('Specify --pbf')
    pbf=args.pbf or files[0]
    self_test()
    out=data/'processed/routing_benchmark'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print('Building OSM graph',out,flush=True)
    begin=time.perf_counter()
    services=args.services or data/'validation/hcmgis/v1/services_v1.parquet'
    p,s,csr,meta=prepare(data/'processed/accessibility',pbf,out,services)
    meta.update(services=services.name,services_sha256=hashlib.sha256(services.read_bytes()).hexdigest())
    meta.update(pbf=pbf.name,preparation_s=time.perf_counter()-begin)
    benchmark(p,s,csr,out,args.workers,args.repeats,args.limits,meta)
