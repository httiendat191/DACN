from pathlib import Path
import sys
import tempfile
import json
import numpy as np
import pandas as pd
import geopandas as gp
from shapely.geometry import Point
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from compare_snapping import compare

with tempfile.TemporaryDirectory() as folder:
    d=Path(folder)
    (d/'run.json').write_text(json.dumps(dict(checks='PASS',args=dict(snap=100,limit=500))))
    pd.DataFrame(dict(x=[0.,1000.],y=[0.,0.])).to_parquet(d/'nodes.parquet')
    for k,v in [('ptr',[0,1,2]),('dst',[1,0]),('weight',[1000.,1000.])]:
        np.save(d/(k+'.npy'),v)
    gp.GeoDataFrame(dict(cell_id=[1,2],ma_xa=['A','A'],total=[10.,20.],age_05=[1.,2.],
        node=[0,-1],gap_m=[0.,np.inf],park_proxy=['yes','unknown'],school_proxy=['no','unknown']),
        geometry=[Point(0,0),Point(400,0)],crs=32648).to_parquet(d/'origins.parquet')
    gp.GeoDataFrame(dict(osm_key=['n1','n2'],service=['park','school'],node=[0,-1],gap_m=[0.,np.inf]),
        geometry=[Point(0,0),Point(850,20)],crs=32648).to_parquet(d/'sites.parquet')
    compare(d,d/'results')
    x=pd.read_parquet(d/'results/origins.parquet')
    assert x.school_edge.tolist()==['no','yes']
    assert abs(x.school_edge_m.iloc[1]-470)<1e-8
