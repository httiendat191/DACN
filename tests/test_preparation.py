import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import prepare_accessibility_data as m
import tempfile
from pathlib import Path
import geopandas as g, shapely as s, rasterio as r, numpy as np
with tempfile.TemporaryDirectory() as t:
 d=Path(t)
 f=d/'a.osm'
 f.write_text('''<osm version="0.6" generator="test">
<node id="1" lat="10" lon="106"><tag k="amenity" v="school"/><tag k="name" v="Primary school"/></node>
<node id="2" lat="10.01" lon="106"/>
<node id="3" lat="10.01" lon="106.01"/>
<way id="10"><nd ref="1"/><nd ref="2"/><tag k="highway" v="residential"/></way>
<way id="11"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="1"/><tag k="leisure" v="park"/></way>
</osm>''')
 a=s.box(105.9,9.9,106.1,10.1)
 w=g.GeoDataFrame(dict(ma_xa=list('abcd'),ten_xa=m.SAMPLE),geometry=[a]+[s.box(106.2+i*.1,10,106.25+i*.1,10.1) for i in range(3)],crs=4326).to_crs(32648)
 m.extract_file(f,d,a)
 (d/'worldpop').mkdir()
 for code in ['T_F','T_M','t_05']:
  with r.open(d/'worldpop'/f'vnm_{code}_2026_CN_100m_R2025A_v1.tif','w',driver='GTiff',height=100,width=100,count=1,dtype='float32',crs=4326,transform=r.transform.from_origin(105.8,10.2,.01,.01)) as ds: ds.write(np.ones((100,100),'float32'),1)
 m.population(d,d,w)
 m.services(d,w)
 m.roads(d)
 m.audit(d,w,None)
 x=m.pd.read_csv(d/'audit_template.csv')
 assert len(x)==2 and x.primary_hint.sum()==1
 x['status']='TP'
 x['ref_id']=['A','B']
 x['source']='test'
 x['date']='2026-12-17'
 x.to_csv(d/'reviewed.csv',index=False)
 m.audit(d,w,d/'reviewed.csv')
 assert m.pd.read_csv(d/'metrics.csv').precision.sum()==2
 print('OK')

