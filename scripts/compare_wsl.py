"""Run the Windows profiling protocol on Linux-local storage."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import hashlib
from importlib.metadata import version
import pandas as pd


def compare(win,linux):
    a,b=[json.loads((d/'run.json').read_text()) for d in (win,linux)]
    for k in ('run','workers','repeats','warmups','limits','probes','seed','spark','master','reuse','checks'):
        if a[k]!=b[k]:
            raise ValueError(f'Protocol differs: {k}')
    for kind in ('measure','probe'):
        keys=['workload','limit_m','variant']
        tables=[]
        for d in (win,linux):
            df=pd.read_csv(d/'jobs.csv')
            df=df[df.phase==kind]
            if kind=='measure' and not df.validation.eq('distance_pass').all():
                raise ValueError('Distance check failed')
            t=df.groupby(keys).seconds.agg(['median','min','max','size']).reset_index()
            if not t['size'].eq(a['repeats' if kind=='measure' else 'probes']).all():
                raise ValueError('Missing measurements')
            if kind=='measure':
                base=t[t.variant.isin(['seq','seq_batch'])].set_index(keys[:2])['median']
                t=t.join(base.rename('seq_s'),on=keys[:2])
                t['speedup']=t.seq_s/t['median']
            tables.append(t)
        result=tables[0].merge(tables[1],on=keys,how='outer',suffixes=('_win','_linux'),indicator=True)
        if not result['_merge'].eq('both').all():
            raise ValueError('Unmatched variants')
        result['win_over_linux']=result.median_win/result.median_linux
        result.drop(columns='_merge').to_csv(linux/(kind+'_comparison.csv'),index=False)
        if kind=='measure':
            print(result[keys+['median_win','median_linux','win_over_linux','speedup_linux']].round(4).to_string(index=False))
    rows=[]
    for d,system in [(win,'Windows'),(linux,'WSL2')]:
        tasks=pd.read_csv(d/'tasks.csv')
        for (backend,label),g in tasks.groupby(['backend','variant']):
            io=g[~g.variant.str.startswith('empty')]
            rows.append(dict(system=system,backend=backend,variant=label,tasks=len(g),
                distinct_pids=g.pid.nunique(),median_pids_per_job=g.groupby('job').pid.nunique().median(),
                graph_accesses=len(io),cache_hits=io.cached.sum(),cache_hit_pct=100*io.cached.mean()))
    stats=pd.DataFrame(rows)
    stats.to_csv(linux/'worker_comparison.csv',index=False)
    print(stats[stats.variant.isin(['spark','spark_original','mp'])].to_string(index=False))


def export_results(source,dest):
    # DrvFS may reject copystat even after all file contents were copied.
    dest.mkdir(parents=True,exist_ok=False)
    for item in source.iterdir():
        target=dest/item.name
        shutil.copyfile(item,target)
        if hashlib.sha256(item.read_bytes()).digest()!=hashlib.sha256(target.read_bytes()).digest():
            raise IOError(f'Export checksum mismatch: {item.name}')


def main():
    root=Path(__file__).resolve().parents[1]
    data=root/'data/processed'
    win=max(f.parent for f in (data/'spark_diagnostics').glob('*/run.json')
            if json.loads(f.read_text())['checks']=='PASS' and 'Windows' in f.read_text())
    meta=json.loads((win/'run.json').read_text())
    graph=data/'routing_benchmark'/meta['run']
    with tempfile.TemporaryDirectory(dir=Path.home(),prefix='routing-') as tmp:
        work=Path(tmp)
        base=work/graph.name
        base.mkdir()
        files=['ptr.npy','dst.npy','weight.npy','sites.parquet']+[f'{k}_{m}.npy'
            for k in ('park','school') for m in meta['limits']]
        print('Windows reference',win.name,'graph',graph.name,flush=True)
        for f in files:
            shutil.copyfile(graph/f,base/f)
        for f in (root/'scripts').glob('*.py'):
            shutil.copyfile(f,work/f.name)
        subprocess.run([sys.executable,'profile_spark.py','--processed',str(work),'--run',str(base)],
                       cwd=work,check=True)
        linux=next((work/'spark_diagnostics').iterdir())
        compare(win,linux)
        (linux/'environment.json').write_text(json.dumps(dict(windows_run=win.name,
            kernel=os.uname().release,os_release=Path('/etc/os-release').read_text(),
            libraries={k:version(k) for k in ('pyspark','apache-sedona','numpy','pandas','shapely','psutil')},
            graph_sha256={k:hashlib.sha256((base/k).read_bytes()).hexdigest() for k in files}),indent=2))
        dest=data/'spark_wsl_comparison'/linux.name
        export_results(linux,dest)
        print('COMPARISON PASS',dest)


if __name__=='__main__':
    main()
