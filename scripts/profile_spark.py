"""Profile local Spark jobs and compare identical distance outputs."""
import argparse
import json
import os
import platform
import random
import time
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import psutil
from benchmark_routing import sequential
from local_sedona import start
from parallel5 import load_graph
from profile_worker import execute,partition


def jobs_for(base,groups,query,parts,mode):
    result=[]
    for kind,limit in query:
        seeds=groups[kind]
        for chunk in np.array_split(np.arange(len(seeds)),parts//len(query)):
            result.append((base,kind,[seeds[i] for i in chunk],limit,mode))
    return result


def run_case(engine,backend,plan,csr):
    mode,query,jobs=plan
    start_time=time.perf_counter()
    records=[]
    outputs={}
    if backend=='seq':
        for path,k,seeds,limit,_ in jobs:
            outputs[k]=sequential(csr,seeds,limit)[0]
        collect=time.perf_counter()
    else:
        if backend=='spark':
            rdd=engine.parallelize(jobs,len(jobs))
            results=(rdd.map(execute).collect() if mode=='original'
                     else rdd.mapPartitions(partition).collect())
        else:
            results=list(engine.map(execute,jobs))
        collect=time.perf_counter()
        for i,(row,arrays) in enumerate(results):
            if row['partition']==-1:
                row['partition']=i
            records.append(row)
            if arrays is not None:
                k=row['service']
                if k not in outputs:
                    outputs[k]=np.full(len(csr[0])-1,np.inf)
                idx,dist=arrays
                outputs[k][idx]=np.minimum(outputs[k][idx],dist)
    stop=time.perf_counter()
    return outputs,records,dict(seconds=stop-start_time,compute_collect_s=collect-start_time,
        merge_s=stop-collect,partitions=len(jobs),pids=len({r['pid'] for r in records}),
        worker_sum_s=sum(r['worker_s'] for r in records),
        payload_bytes=sum(r['payload_bytes'] for r in records),
        cache_hits=sum(r['cached'] for r in records))


def append(out,filename,rows):
    f=out/filename
    pd.DataFrame(rows).to_csv(f,mode='a',index=False,header=not f.exists())


def profile(base,out,groups,workers=4,warmups=2,repeats=5,probes=3,limits=(500,1000)):
    base=base.resolve()
    out.mkdir(parents=True)
    print('Output',out,flush=True)
    csr=load_graph(base)
    if len(csr[0])-1>np.iinfo(np.int32).max:
        raise ValueError('Graph too large for compact indices')
    refs={(k,m):np.load(base/f'{k}_{m}.npy',mmap_mode='r') for k in groups for m in limits}
    if workers%2 or workers<2 or len(groups)!=2 or min(repeats,probes)<1 or warmups<0:
        raise ValueError('Require even workers, two services and valid repetition counts')
    os.environ['PYTHONPATH']=os.pathsep.join([str(Path(__file__).resolve().parent),os.environ.get('PYTHONPATH','')])
    meta=dict(run=base.name,workers=workers,logical_cpu=psutil.cpu_count(),physical_cpu=psutil.cpu_count(False),
              ram=psutil.virtual_memory().total,cpu=platform.processor(),python=platform.python_version(),
              platform=platform.platform(),warmups=warmups,repeats=repeats,probes=probes,limits=limits,seed=42)
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            meta['cpu']=winreg.QueryValueEx(key,'ProcessorNameString')[0]
    rng=random.Random(42)
    queries=[(k,m) for m in limits for k in groups]
    # Batch computes one maximum-radius search per service. Smaller limits
    # are exact truncations, verified after timing for every backend.
    batch=[(k,max(limits)) for k in groups]
    history=set()
    counter=0

    def measure(engine,backend,label,query,parts,mode,phase,rep):
        nonlocal counter
        counter+=1
        jobs=jobs_for(base,groups,query,parts,mode)
        outputs,records,stats=run_case(engine,backend,(mode,query,jobs),csr)
        if mode in ('original','compact'):
            for k,m in query:
                np.testing.assert_allclose(outputs[k],refs[k,m],atol=1e-8,rtol=0,equal_nan=False)
                if len(query)>1:
                    for radius in limits:
                        truncated=np.where(outputs[k]<=radius,outputs[k],np.inf)
                        np.testing.assert_allclose(truncated,refs[k,radius],atol=1e-8,rtol=0,equal_nan=False)
        key=dict(job=counter,phase=phase,iteration=rep,backend=backend,variant=label,
                 workload='batch' if len(query)>1 else query[0][0],limit_m=query[0][1])
        seen={(backend,row['pid']) for row in records}
        stats['seen_pids']=len(history&seen)
        history.update(seen)
        if records:
            append(out,'tasks.csv',[{**key,**r} for r in records])
        append(out,'jobs.csv',[{**key,**stats,'validation':'distance_pass' if outputs else 'diagnostic'}])
        print(counter,phase,label,key['workload'],key['limit_m'],round(stats['seconds'],3),
              's | PIDs',stats['pids'],'cache hits',stats['cache_hits'],flush=True)
        return sum(r['vertices'] for r in records)

    for backend in ('seq','mp','spark'):
        pool=spark=engine=None
        t=time.perf_counter()
        if backend=='mp':
            pool=engine=ProcessPoolExecutor(max_workers=workers)
        if backend=='spark':
            spark=start(workers,reuse=True)
            engine=spark.sparkContext
            meta.update(spark=spark.version,master=engine.master,
                        reuse=engine.getConf().get('spark.python.worker.reuse'),
                        java=engine._jvm.java.lang.System.getProperty('java.version'))
        meta[backend+'_init_s']=time.perf_counter()-t
        try:
            if backend=='spark':
                probe_query=[queries[0]]
                for rep in range(probes):
                    order=[(n,mode) for n in (workers,workers*2)
                           for mode in ('empty','open','count','compact')]
                    rng.shuffle(order)
                    counts={}
                    for n,mode in order:
                        count=measure(engine,backend,f'{mode}_{n}',probe_query,n,mode,'probe',rep)
                        if mode in ('compact','count'):
                            if counts.setdefault(n,count)!=count:
                                raise ValueError('Count probe mismatch')
            plans=[]
            for q in queries:
                if backend=='spark':
                    plans.append(('spark_original',[q],workers*2,'original'))
                plans.append((backend,[q],1 if backend=='seq' else workers,'compact'))
            plans.append((backend+'_batch',batch,len(batch) if backend=='seq' else workers,'compact'))
            for rep in range(-warmups,repeats):
                rng.shuffle(plans)
                for label,query,n,mode in plans:
                    measure(engine,backend,label,query,n,mode,'warmup' if rep<0 else 'measure',rep)
        finally:
            if pool is not None:
                pool.shutdown()
            if spark is not None:
                spark.stop()
    df=pd.read_csv(out/'jobs.csv')
    for phase in ('measure','probe'):
        tab=df[df.phase==phase].groupby(['workload','limit_m','variant']).agg(
            median_s=('seconds','median'),min_s=('seconds','min'),max_s=('seconds','max'),
            collect_compute_s=('compute_collect_s','median'),merge_s=('merge_s','median'),
            median_pids=('pids','median'),seen_pids=('seen_pids','median'),cache_hits=('cache_hits','median'),
            payload_bytes=('payload_bytes','median'),runs=('job','size')).reset_index()
        if phase=='measure':
            ref=tab[tab.variant.isin(['seq','seq_batch'])][['workload','limit_m','median_s']]
            tab=tab.merge(ref.rename(columns={'median_s':'seq_s'}),on=['workload','limit_m'])
            tab['speedup']=tab.seq_s/tab.median_s
            print(tab[['workload','limit_m','variant','median_s','speedup']].to_string(index=False))
        tab.to_csv(out/(phase+'_summary.csv'),index=False)
    meta['checks']='PASS'
    (out/'run.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print('PASS',out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--processed',type=Path,default=Path(__file__).resolve().parents[1]/'data/processed')
    parser.add_argument('--run',type=Path)
    args=parser.parse_args()
    base=args.run or max(f.parent for f in (args.processed/'routing_benchmark').glob('*/run.json')
                        if json.loads(f.read_text())['checks']=='PASS')
    import geopandas as gp
    sites=gp.read_parquet(base/'sites.parquet')
    groups={}
    for k in ('park','school'):
        sub=sites[(sites.service==k)&(sites.node>=0)]
        sub=sub.iloc[np.lexsort((sub.geometry.y,sub.geometry.x))]
        groups[k]=list(zip(sub.node,sub.gap_m))
    profile(base,args.processed/'spark_diagnostics'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'),groups)
