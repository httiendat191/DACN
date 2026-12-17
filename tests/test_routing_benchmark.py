from pathlib import Path
import tempfile
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import geopandas as gp
import pandas as pd
import shapely as sh
from benchmark_routing import benchmark
from osm_routing import network,project,split

if __name__=='__main__':
    roads=gp.GeoDataFrame({'oneway:foot':['no','no'],'osm_key':['w1','w2']},
        geometry=[sh.LineString([(0,0),(1000,0)]),sh.LineString([(1000,0),(1200,0)])],crs=32648)
    osm,xy,edges=network(roads,[(1,[101,102]),(2,[103,104])])
    assert len(osm)==4
    p=gp.GeoDataFrame(dict(ma_xa=['A','B'],total=[10.,20.],age_05=[1.,2.]),
                      geometry=sh.points([[200,10],[1100,10]]),crs=32648)
    s=gp.GeoDataFrame(dict(service=['park','school']*4),
                      geometry=sh.points([[600,10],[800,10]]*4),crs=32648)
    e,g,t=project(xy,edges,sh.points([[200,10],[1100,10]]+[[600,10],[800,10]]*4))
    ids,csr=split(xy,edges,e,t)
    p['node'],p['gap_m']=ids[:2],g[:2]
    s['node'],s['gap_m']=ids[2:],g[2:]
    with tempfile.TemporaryDirectory() as folder:
        d=Path(folder)
        benchmark(p,s,csr,d,2,1,[500],{})
        assert p.park_500.tolist()==['yes','no'] and p.school_500.tolist()==['no','no']
        assert len(pd.read_csv(d/'benchmark.csv'))==6
