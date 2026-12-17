"""Linux-only exploratory strong scaling and break-even sweep on a fixed graph."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import psutil
from compare_wsl import export_results
from profile_spark import jobs_for, run_case, load_graph, start

WORKERS=(1,2,4,8,16)
RADII=(100,200,300,400,500,800,1000)
KINDS=('park','school')


def measure(engine_name,p,smoke):
    import geopandas as gp
    base=Path('graph').resolve()
    csr=load_graph(base)
    sites=gp.read_parquet(base/'sites.parquet')
    groups={}
    refs={}
    for k in KINDS:
        sub=sites[(sites.service==k)&(sites.node>=0)]
        sub=sub.iloc[np.lexsort((sub.geometry.y,sub.geometry.x))]
        groups[k]=list(zip(sub.node,sub.gap_m))
        refs[k]=np.load(base/f'{k}_1000.npy',mmap_mode='r')
    radii=(500,) if smoke or (p!=4 and engine_name!='seq') else RADII
    plans={}
    for k in KINDS:
        for radius in radii:
            query=[(k,radius)]
            plans[k,radius]=('compact',query,jobs_for(base,groups,query,p,'compact'))
    rng=random.Random(42)
    engine=pool=spark=None
    t=time.perf_counter()
    if engine_name=='mp':
        pool=engine=ProcessPoolExecutor(max_workers=p)
    elif engine_name=='spark':
        spark=start(p,reuse=True)
        engine=spark.sparkContext
    init=time.perf_counter()-t
    rows=[]
    try:
        if spark and (engine.master!=f'local[{p}]' or engine.defaultParallelism!=p):
            raise RuntimeError('Unexpected Spark parallelism')
        for iteration in (range(-1,1) if smoke else range(-2,5)):
            order=list(plans)
            rng.shuffle(order)
            for k,radius in order:
                outputs,tasks,stats=run_case(engine,engine_name,plans[k,radius],csr)
                actual=outputs[k]
                expected=np.where(refs[k]<=radius,refs[k],np.inf)
                np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-8,equal_nan=False)
                reached=int(np.isfinite(actual).sum())
                rows.append(dict(engine=engine_name,workers=p,service=k,radius=radius,
                    iteration=iteration,init_s=init,reached=reached,
                    partial_vertices=sum(x['vertices'] for x in tasks) if tasks else reached,
                    checks='PASS',**stats))
                del outputs,actual,expected
            print(engine_name,p,'iteration',iteration,'OK',flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
        if spark is not None:
            spark.stop()
    pd.DataFrame(rows).to_csv(f'raw/{engine_name}_{p}.csv',index=False)


def summarize(raw,out,smoke):
    df=raw[raw.iteration>=0]
    s=df.groupby(['service','radius','engine','workers']).seconds.agg(
        median_s='median',min_s='min',max_s='max',runs='size').reset_index()
    if len(s)!=(14 if smoke else 58) or not s.runs.eq(1 if smoke else 5).all():
        raise ValueError('Incomplete benchmark')
    seq=s[s.engine=='seq'].set_index(['service','radius'])
    s=s.join(seq.median_s.rename('seq_s'),on=['service','radius'])
    s=s.join(seq.min_s.rename('seq_min_s'),on=['service','radius'])
    s['speedup_vs_seq']=s.seq_s/s.median_s
    s['efficiency_vs_seq']=s.speedup_vs_seq/s.workers
    s['all_faster']=s.max_s<s.seq_min_s
    scaling=s[s.radius==500].copy()
    one=scaling[scaling.workers==1].set_index(['service','engine']).median_s
    scaling=scaling.join(one.rename('one_worker_s'),on=['service','engine'])
    scaling['strong_speedup']=scaling.one_worker_s/scaling.median_s
    scaling['strong_efficiency']=scaling.strong_speedup/scaling.workers
    scaling.to_csv(out/'strong_scaling.csv',index=False)
    sweep=s[(s.workers==4)|(s.engine=='seq')].sort_values(['service','engine','radius'])
    sweep.to_csv(out/'thresholds.csv',index=False)
    crossings=[]
    for (k,e),g in sweep[sweep.engine!='seq'].groupby(['service','engine']):
        faster=g.speedup_vs_seq.to_numpy()>1
        radii=g.radius.to_numpy()
        changes=np.flatnonzero(faster[1:]!=faster[:-1])
        crossings.append(dict(service=k,engine=e,workers=4,
            first_faster_m=int(radii[faster][0]) if faster.any() else None,
            faster_at_min=bool(faster[0]),all_faster_radii=' '.join(map(str,radii[faster])),
            transitions=' | '.join(f'{radii[i]}-{radii[i+1]}: '+('gain' if faster[i+1] else 'loss')
                                   for i in changes)))
    pd.DataFrame(crossings).to_csv(out/'break_even.csv',index=False)
    raw.to_csv(out/'measurements.csv',index=False)
    print(scaling[['service','engine','workers','median_s','speedup_vs_seq','strong_speedup']].round(3).to_string(index=False))
    print(pd.DataFrame(crossings).to_string(index=False))


def main(smoke=False):
    if platform.system()!='Linux':
        raise SystemExit('Run via Ubuntu WSL2')
    root=Path(__file__).resolve().parents[1]
    data=root/'data/processed'
    ref=max((f for f in (data/'spark_wsl_comparison').glob('*/run.json')
             if json.loads(f.read_text())['checks']=='PASS'))
    graph=data/'routing_benchmark'/json.loads(ref.read_text())['run']
    meta=json.loads((graph/'run.json').read_text())
    if meta['checks']!='PASS' or meta['snap_m']!=100:
        raise ValueError('Unexpected graph')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    target=data/('scaling_tests' if smoke else 'routing_scaling')/stamp
    print('Graph',graph.name,'Output',target,flush=True)
    with tempfile.TemporaryDirectory(dir=Path.home(),prefix='scaling-') as tmp:
        work=Path(tmp)
        for sub in ('graph','results','raw'):
            (work/sub).mkdir()
        for name in ('sites.parquet','park_1000.npy','school_1000.npy','ptr.npy','weight.npy','dst.npy'):
            shutil.copyfile(graph/name,work/'graph'/name)
        for src in (root/'scripts').glob('*.py'):
            shutil.copyfile(src,work/src.name)
        env=dict(os.environ,PYTHONPATH=str(work),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                 MKL_NUM_THREADS='1',PYTHONHASHSEED='42')
        configs=[(e,p) for p in ((1,4,16) if smoke else WORKERS) for e in ('mp','spark')]
        random.Random(42).shuffle(configs)
        configs.insert(len(configs)//2,('seq',1))
        for e,p in configs:
            print('Starting',e,p,flush=True)
            subprocess.run([sys.executable,'scale_linux.py','--case',e,str(p)]+(['--smoke'] if smoke else []),
                           cwd=work,env=env,check=True)
        out=work/'results'
        raw=pd.concat([pd.read_csv(f) for f in sorted((work/'raw').glob('*.csv'))],ignore_index=True)
        summarize(raw,out,smoke)
        cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines()
                  if x.startswith('model name')),platform.processor())
        info=dict(checks='PASS',smoke=smoke,graph=graph.name,linux_reference=ref.parent.name,
                  system=platform.platform(),cpu=cpu,logical_cpu=psutil.cpu_count(),ram=psutil.virtual_memory().total,
                  python=platform.python_version(),versions={k:version(k) for k in
                  ['pyspark','apache-sedona','jdk4py','numpy','pandas','psutil']},
                  execution_order=configs,seed=42,rows=len(raw),warmups=1 if smoke else 2,
                  repeats=1 if smoke else 5,partitions='one per worker',time_zone='UTC')
        (out/'run.json').write_text(json.dumps(info,indent=2),encoding='utf8')
        export_results(out,target)
        print('SMOKE PASS' if smoke else 'SCALING PASS',target,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--case',nargs=2)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.case:
        measure(args.case[0],int(args.case[1]),args.smoke)
    else:
        main(args.smoke)
