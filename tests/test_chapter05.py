import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import geopandas as gp
import numpy as np
from shapely.geometry import LineString, Point, MultiPolygon
from chapter05 import graph, search, classify, components, run


class Routing(unittest.TestCase):
    def setUp(self):
        self.roads = gp.GeoDataFrame({"oneway:foot":["yes", "no"]}, geometry=[
            LineString([(0,0),(200,0),(480,0)]), LineString([(100,-50),(100,50)])], crs=32648)
        _, self.csr = graph(self.roads)

    def test_crossing_and_direction(self):
        self.assertEqual(len(set(components(self.csr))), 2)
        self.assertEqual(search(self.csr, [(0,0)], 500), {0:0})
        self.assertEqual(search(self.csr, [(4,10),(4,20),(3,400)], 500), {4:10,3:290,0:490})
        self.assertNotIn(0, search(self.csr, [(4,21)], 500))

    def test_threshold(self):
        p = gp.GeoDataFrame(dict(node=[0,0,0,-1,1,1], gap_m=[9,10,11,np.inf,0,0]))
        labels = classify(p, {0:490}, 500, np.array([0,0,0,0,1,0], bool))
        self.assertEqual(labels.tolist(), ["yes","yes","no","unknown","unknown","no"])

    def test_pipeline(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            self.roads.to_file(d/"walk.gpkg", layer="walk_candidates")
            gp.GeoDataFrame(dict(ma_xa=["A","B"], total=[10.,20.], age_05=[1.,2.]),
                geometry=[Point(0,10), Point(200,10)], crs=32648).to_parquet(d/"population.parquet")
            gp.GeoDataFrame(dict(osm_key=["w1","n2","n3"], service=["park","school","park"],
                source_geometry=["MultiPolygon","Point","Point"], entrance=[None]*3,
                review_status=["TP"]*3), geometry=[Point(480,10),Point(480,11),Point(480,12)],
                crs=32648).to_parquet(d/"service_candidates.parquet")
            gp.GeoDataFrame(dict(osm_key=["w1"]), geometry=[MultiPolygon([Point(480,10).buffer(5)])],
                crs=32648).to_file(d/"osm.gpkg", layer="multipolygons")
            run(SimpleNamespace(data=d,out=d,limit=500,snap=100,workers=2))
            p = gp.read_parquet(next(d.glob("*/origins.parquet")))
            self.assertEqual(p.park_proxy.tolist(), ["yes","yes"])
            self.assertEqual(p.school_proxy.tolist(), ["no","yes"])


if __name__ == "__main__":
    unittest.main()
