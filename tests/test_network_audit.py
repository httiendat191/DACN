import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import geopandas as gp
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point, box
from audit_network import audit, graph, components, snap, sh
from osm_way_refs import decode_refs


class AuditTest(unittest.TestCase):
    def test_small_network(self):
        self.assertEqual(list(decode_refs(bytes([20,3,6]))),[10,8,11])
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/'accessibility').mkdir()
            ways=gp.GeoDataFrame(dict(osm_key=['w1','w2','w3'],bridge=['no']*3,
                tunnel=['no']*3,layer=['0']*3, **{'oneway:foot':['no']*3}),
                geometry=[LineString([(0,0),(300,0)]),LineString([(300,0),(400,0)]),
                          LineString([(405,0),(600,0)])],crs=32648)
            ways.to_file(d/'accessibility/walk.gpkg',layer='walk_candidates')
            gp.GeoDataFrame(dict(ma_xa=['A','B'],ten_xa=['Test','Côn Đảo']),
                geometry=[box(-50,-50,402,200),box(403,-50,700,200)],crs=32648).to_file(
                d/'study_area.gpkg',layer='wards')
            xy,csr=graph(ways)
            pd.DataFrame(dict(x=xy[:,0],y=xy[:,1],component=components(csr))).to_parquet(d/'nodes.parquet')
            for name,v in zip(('ptr','dst','weight'),csr):
                np.save(d/(name+'.npy'),v)
            tree=sh.STRtree(sh.points(xy))
            p=gp.GeoDataFrame(dict(cell_id=[1,2,3],ma_xa=['A','A','B'],total=[5.,6.,7.],
                age_05=[1.,1.,1.],park_proxy=['yes','unknown','no'],school_proxy=['yes','unknown','no']),
                geometry=[Point(0,0),Point(150,5),Point(600,0)],crs=32648)
            s=gp.GeoDataFrame(dict(osm_key=['n1','n2'],ma_xa=['A','A'],service=['park','school'],
                name=['P','S']),geometry=[Point(0,0),Point(0,0)],crs=32648)
            for key,x in [('origins',p),('sites',s)]:
                snap(x,tree,100).to_parquet(d/(key+'.parquet'))
            with patch('audit_network.read_ways',return_value=[(1,[1,2]),(2,[3,4]),(3,[5,6])]):
                audit(d,d,d/'fixture.pbf',d)
            stats=pd.read_csv(d/'sensitivity.csv')
            self.assertEqual(stats.loc[stats.cap_m==100,'near_line_cells'].tolist(),[1,1])
            self.assertEqual(len(pd.read_csv(d/'near_misses.csv')),2)
            self.assertEqual(len(list(d.glob('*.png'))),5)


if __name__=='__main__':
    unittest.main()
