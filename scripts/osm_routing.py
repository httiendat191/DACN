"""Build an undirected OSM ID graph, then insert projected points."""
import numpy as np
import pandas as pd
import geopandas as gp
import shapely as sh
from osm_way_refs import read_ways
from edge_snap import project, split


def network(roads,ways):
    if not roads['oneway:foot'].fillna('no').eq('no').all():
        raise ValueError('Expected bidirectional pedestrian data')
    xy,owner=sh.get_coordinates(roads.geometry.array,return_index=True)
    bounds=np.r_[0,np.flatnonzero(np.diff(owner))+1,len(owner)]
    lookup={int(k[1:]):i for i,k in enumerate(roads.osm_key)}
    if len(lookup)!=len(roads) or len(bounds)!=len(roads)+1:
        raise ValueError('Duplicate or empty OSM way')
    refs=np.full(len(owner),-1,dtype=np.int64)
    for wid,seq in ways:
        i=lookup[wid]
        if len(seq)!=bounds[i+1]-bounds[i]:
            raise ValueError(f'Node count mismatch on {wid}')
        refs[bounds[i]:bounds[i+1]]=seq
    if (refs<0).any():
        raise ValueError('Missing OSM way references')
    osm,first,idx=np.unique(refs,return_index=True,return_inverse=True)
    coords=xy[first]
    np.testing.assert_allclose(coords[idx],xy,atol=1e-6,rtol=0)
    i=np.flatnonzero((owner[:-1]==owner[1:])&(idx[:-1]!=idx[1:]))
    edges=np.unique(np.sort(np.column_stack([idx[i],idx[i+1]]),axis=1),axis=0)
    return osm,coords,edges


def prepare(base,pbf,out,services):
    roads=gp.read_file(base/'walk.gpkg',layer='walk_candidates',columns=['osm_key','oneway:foot'])
    p=gp.read_parquet(base/'population.parquet')
    p=p[p.total>0].reset_index(drop=True)
    s=gp.read_parquet(services).reset_index(drop=True)
    if (s.osm_key.nunique()!=1887 or len(s)!=1887 or
            s.service.value_counts().to_dict()!={'park':1138,'school':749} or
            'n11601268350' in set(s.osm_key)):
        raise ValueError('Expected the reviewed Chapter 4 service set')
    if any(x.crs.to_epsg()!=32648 for x in [roads,p,s]) or s.review_status.isin(['FP','EXCLUDE']).any():
        raise ValueError('Check CRS or service review')
    wanted={int(k[1:]) for k in roads.osm_key}
    osm,xy,edges=network(roads,read_ways(pbf,wanted))
    del roads,wanted
    print('Edge snapping',len(osm),'OSM nodes',flush=True)
    points=np.r_[p.geometry.to_numpy(),s.geometry.to_numpy()]
    chosen,gap,pos=project(xy,edges,points,100)
    ids,csr=split(xy,edges,chosen,pos)
    pd.DataFrame(dict(osm_id=osm,x=xy[:,0],y=xy[:,1])).to_parquet(out/'nodes.parquet')
    for frame,sl in [(p,slice(None,len(p))),(s,slice(len(p),None))]:
        frame['node']=ids[sl]
        frame['gap_m']=gap[sl]
        frame['offset_m']=pos[sl]
        for j,key in enumerate(['osm_start','osm_end']):
            frame[key]=np.where(chosen[sl]>=0,osm[edges[chosen[sl],j]],-1)
    s.to_parquet(out/'sites.parquet',index=False)
    return p,s,csr,dict(osm_nodes=len(osm),segments=len(edges),augmented_nodes=len(csr[0])-1,
                        arcs=len(csr[1]),origins=len(p),sites=len(s),unmatched_cells=int((p.node<0).sum()),
                        unmatched_sites=int((s.node<0).sum()))
