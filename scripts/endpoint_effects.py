"""Separate origin and service effects using the saved projected offsets."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import json
from routing5 import search
from edge_snap import split

d=Path(sys.argv[1])
base=d.parents[1]/'pedestrian_routing'/json.loads((d/'checks.json').read_text())['baseline']
xy=pd.read_parquet(base/'nodes.parquet')[['x','y']].to_numpy()
p,s=[pd.read_parquet(d/(f+'.parquet')) for f in ('origins','services')]
v,u=[pd.read_parquet(base/(f+'.parquet')) for f in ('origins','sites')]
assert v.cell_id.equals(p.cell_id) and u.osm_key.equals(s.osm_key)
ptr,dst=[np.load(base/(f+'.npy')) for f in ('ptr','dst')]
src=np.repeat(np.arange(len(xy)),np.diff(ptr))
edges=np.column_stack((src[src<dst],dst[src<dst]))
t=pd.concat([p,s],ignore_index=True)
n=len(xy)
edges=edges[np.lexsort((edges[:,1],edges[:,0]))]
keys=edges[:,0]*n+edges[:,1]
chosen=np.searchsorted(keys,(t.start_node*n+t.end_node).to_numpy())
chosen[t.start_node<0]=-1
ids,csr=split(xy,edges,chosen,t.offset_m.to_numpy())
out=[]
for k,b in [('park','total'),('school','age_05')]:
 for j in ('vertex','edge'):
  sn=u.node if j=='vertex' else ids[len(p):]
  m=s.service==k
  best=search(csr,zip(sn[m],s[j+'_m'][m]),500)
  for i in ('vertex','edge'):
   pn=v.node if i=='vertex' else pd.Series(ids[:len(p)])
   hit=pn.map(best)+p[i+'_m']<=500
   if i==j: np.testing.assert_array_equal(hit,p[k+'_'+i]=='yes')
   tab=p[b].where(hit,0).groupby(p.ma_xa).sum()
   tab.loc['CITY']=tab.sum()
   out.append(tab.rename('yes').reset_index().assign(service=k,origin=i,destination=j))
r=pd.concat(out)
print(r[r.ma_xa.isin(['CITY','27190','26710'])].to_string(index=False))
r.to_csv(d/'endpoint_effects.csv',index=False,encoding='utf-8-sig')

