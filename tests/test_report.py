"""Small, deterministic checks independent of the actual benchmark timings."""
import sys, unittest
from pathlib import Path
from collections import Counter
import numpy as np
import geopandas as gp
import shapely as sh

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pipeline_benchmark import project_mt
from edge_snap import project
from hourly_pilot import SCHEDULE, is_open
from source_experiments import groups, morton

class ReportTests(unittest.TestCase):
    def test_projection(self):
        xy=np.array([[0.,0.],[100.,0.],[0.,20.],[100.,20.]])
        edges=np.array([[0,1],[2,3]])
        pts=sh.points([[50.,10.],[0.,-10.],[55.,-11.],[100.,20.]]*20)
        expected=project(xy,edges,pts,10)
        self.assertEqual(list(expected[0][:4]),[0,0,-1,1])
        for a,b in zip(expected, project_mt(xy,edges,pts,10,4)):
            np.testing.assert_array_equal(a,b)

    def test_groups(self):
        s=gp.GeoDataFrame(dict(node=np.arange(17),gap_m=np.arange(17)*.5),
                          geometry=sh.points([[k%4,k//4] for k in range(17)]))
        ptr=np.arange(18)
        for k in [4,8,16]:
            for mode in ['xy','random','morton','balanced']:
                slices=groups(s,k,mode,ptr)
                self.assertEqual(len(slices),k)
                self.assertEqual(Counter(item for group in slices for item in group),Counter(zip(s.node,s.gap_m)))
        np.testing.assert_array_equal(morton(np.array([0,1,0,1]),np.array([0,0,1,1])),[0,1,2,3])

    def test_schedules(self):
        for day in 'WS':
            self.assertEqual(sum(is_open('24/7',day,h) for h in range(24)),24)
            self.assertFalse(is_open('Mo 00:00-24:00',day,0))
            self.assertTrue(is_open('Mo-Su 18:00-23:00',day,18))
            self.assertFalse(is_open('Mo-Su 18:00-23:00',day,23))
            self.assertEqual(is_open('Fr-Su,PH 08:00-18:00',day,8),day=='S')
        self.assertNotIn('forever',SCHEDULE)
if __name__=='__main__':
    unittest.main()

