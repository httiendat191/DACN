"""Read-only audit of a completed pedestrian routing run."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import geopandas as gp
import numpy as np
import pandas as pd
import shapely as sh
from chapter05 import components, nearby
from routing5 import graph, search, classify, snap
from osm_way_refs import read_ways


def csv(table, path):
    table.to_csv(path, index=False, encoding="utf-8-sig")


def topology(roads, nodes, csr, ways, out):
    xy, owner = sh.get_coordinates(roads.geometry.array, return_index=True)
    starts = np.r_[0, np.flatnonzero(np.diff(owner))+1, len(owner)]
    ids = {int(k[1:]): i for i, k in enumerate(roads.osm_key)}
    if len(ids) != len(roads):
        raise ValueError("Duplicate way IDs")
    refs = np.full(len(owner), -1, dtype=np.int64)
    counts = np.full(len(roads), -1)
    for wid, seq in ways:
        i = ids[wid]
        counts[i] = len(seq)
        if len(seq) == starts[i+1]-starts[i]:
            refs[starts[i]:starts[i+1]] = seq
    bad = counts != np.diff(starts)
    csv(roads[['osm_key']].assign(pbf_count=counts, geometry_count=np.diff(starts))[bad],
        out/'unresolved_ways.csv')
    _, vertex = np.unique(xy, axis=0, return_inverse=True)
    vertex = vertex.ravel()
    pairs = pd.DataFrame(dict(node=vertex, osm_node=refs))
    pairs = pairs[refs >= 0].drop_duplicates()
    conflict = pairs.node.duplicated(False) | pairs.osm_node.duplicated(False)
    suspect = pairs[conflict]
    rows = np.isin(vertex, suspect.node)
    issues = pd.DataFrame(dict(node=vertex[rows], osm_node=refs[rows],
                              osm_key=roads.osm_key.to_numpy()[owner[rows]]))
    csv(issues.join(nodes, on='node'), out/'node_conflicts.csv')
    info = dict(unresolved_ways=int(bad.sum()), matched_ways=int((~bad).sum()),
                merged_coordinates=int(pairs.node.duplicated().sum()),
                split_references=int(pairs.osm_node.duplicated().sum()))
    if not bad.any():
        code, unique = pd.factorize(refs)
        i = np.flatnonzero(owner[1:] == owner[:-1])
        src, dst = code[i], code[i+1]
        ptr = np.r_[0, np.bincount(src, minlength=len(unique)).cumsum()]
        labels = components((ptr, dst[src.argsort()], None))
        sizes = np.bincount(labels)
        info.update(osm_vertices=len(unique), osm_components=int((sizes>0).sum()),
                    osm_largest=int(sizes.max()))
        csv(pd.DataFrame(dict(node=vertex, osm_component=labels[code])).drop_duplicates()
            .join(nodes.component,on='node').groupby(['component','osm_component'])
            .size().reset_index(name='vertices'), out/'component_overlap.csv')
    ptr, dst, _ = csr
    deg = np.diff(ptr)
    info.update(dead_ends=int((deg==1).sum()), isolated=int((deg==0).sum()))
    # This run has symmetric arcs. Compare ends to nearby lines of other components.
    ends = np.flatnonzero(deg==1)
    pt = sh.points(nodes[['x','y']].to_numpy()[ends])
    lines = roads.geometry.array
    a,b = sh.STRtree(lines).query(pt, predicate='dwithin', distance=10)
    comp = nodes.component.to_numpy()
    line_node = vertex[starts[:-1]]
    keep = comp[ends[a]] != comp[line_node[b]]
    a,b = a[keep], b[keep]
    close = roads.iloc[b][['osm_key','bridge','tunnel','layer']].reset_index(drop=True)
    close['gap_m'] = sh.distance(pt[a], lines.take(b))
    close['node'] = ends[a]
    close['other_component'] = comp[line_node[b]]
    close = close.sort_values(['gap_m','osm_key']).drop_duplicates('node').join(nodes,on='node')
    csv(close, out/'near_misses.csv')
    info['near_misses_10m'] = len(close)
    return info, close, issues.node.unique()


def sensitivity(pop, sites, nodes, roads, csr, out):
    tree = sh.STRtree(sh.points(nodes[['x','y']].to_numpy()))
    p, s = [snap(x, tree, 200) for x in (pop, sites)]
    for x, old in [(p,pop),(s,sites)]:
        np.testing.assert_array_equal(np.where(x.gap_m<=100,x.node,-1), old.node)
        np.testing.assert_allclose(np.where(x.gap_m<=100,x.gap_m,np.inf),old.gap_m)
    del tree
    line_tree = sh.STRtree(roads.geometry.array)
    for x in (p,s):
        (row,_),dist = line_tree.query_nearest(x.geometry.array, max_distance=200,
                                               return_distance=True, all_matches=False)
        gaps = np.full(len(x),np.inf)
        gaps[row] = dist
        x['line_m'] = gaps
        if (gaps > x.gap_m.to_numpy()+1e-6).any():
            raise ValueError("Invalid line distance")
    csv(s[['osm_key','service','name','node','gap_m','line_m','ma_xa']].sort_values('gap_m',ascending=False),
        out/'service_distances.csv')
    p[['cell_id','ma_xa','total','age_05','node','gap_m','line_m','geometry']].to_parquet(out/'distances.parquet')
    records = []
    for cap in (50,100,150,200):
        print("Snap",cap,flush=True)
        a = p.copy()
        a.loc[a.gap_m>cap,'node'] = -1
        for kind, weight in [('park','total'),('school','age_05')]:
            sub = s[s.service==kind]
            ok = sub.gap_m<=cap
            best = search(csr, zip(sub.node[ok],sub.gap_m[ok]), 500)
            labels = classify(a,best,500,nearby(a,sub.geometry[~ok].array,500))
            base = pop[kind+'_proxy']
            if cap==100:
                np.testing.assert_array_equal(labels,base)
            w = a[weight]
            missed = a.node<0
            rescue = missed & (a.line_m<=cap)
            records.append(dict(service=kind,cap_m=cap,origins=len(a),sites=len(sub),
                unmatched_cells=int(missed.sum()),unmatched_weight=w[missed].sum(),
                unmatched_sites=int((~ok).sum()),near_line_cells=int(rescue.sum()),
                near_line_weight=w[rescue].sum(),near_line_sites=int((~ok & (sub.line_m<=cap)).sum()),
                changed_weight=w[base!=labels].sum(),total=w.sum(),
                **{k:w[labels==k].sum() for k in ('yes','no','unknown')}))
    csv(pd.DataFrame(records),out/'sensitivity.csv')
    return p


def audit(run, data, pbf, out):
    print("Checking graph against saved run",flush=True)
    roads = gp.read_file(data/'accessibility/walk.gpkg',layer='walk_candidates').reset_index(drop=True)
    wards = gp.read_file(data/'study_area.gpkg',layer='wards')
    nodes = pd.read_parquet(run/'nodes.parquet').reset_index(drop=True)
    p,s = [gp.read_parquet(run/(k+'.parquet')).reset_index(drop=True) for k in ('origins','sites')]
    if any(g.crs.to_epsg()!=32648 for g in (p,s,roads,wards)):
        raise ValueError("Expected EPSG:32648")
    if not roads['oneway:foot'].fillna('no').eq('no').all():
        raise ValueError("Dead-end diagnostic expects bidirectional roads")
    xy,csr = graph(roads)
    np.testing.assert_array_equal(xy,nodes[['x','y']])
    for key,v in zip(('ptr','dst','weight'),csr):
        np.testing.assert_array_equal(v,np.load(run/(key+'.npy'),mmap_mode='r'))
    np.testing.assert_array_equal(components(csr),nodes.component)
    print("Comparing OSM node IDs",flush=True)
    wanted = {int(k[1:]) for k in roads.osm_key}
    info,close,conflicts = topology(roads,nodes,csr,read_ways(pbf,wanted),out)
    c = nodes.groupby('component').size().to_frame('vertices').sort_values('vertices',ascending=False)
    for x in (p,s):
        x['component'] = x.node.map(nodes.component)
    c = c.join(p.groupby('component')[['total','age_05']].sum()).join(
        pd.crosstab(s.component,s.service)).fillna(0)
    csv(c.reset_index(),out/'components.csv')
    print("Checking nearest nodes and lines",flush=True)
    points = sensitivity(p,s,nodes,roads,csr,out)
    table = p[['ma_xa','total','age_05']].copy()
    table['unmatched'] = (p.node<0).astype(int)
    table['unmatched_population'] = p.total.where(p.node<0,0)
    table['near_line_population'] = p.total.where((p.node<0)&(points.line_m<=100),0)
    tab = table.groupby('ma_xa').sum()
    tab['pct'] = 100*tab.unmatched_population/tab.total
    wards = wards.merge(tab.reset_index(),on='ma_xa',how='left')
    csv(wards.drop(columns='geometry').sort_values('unmatched_population',ascending=False),out/'wards.csv')
    from network_maps import render
    render(out,wards,nodes,c,close,conflicts,p,s,points)
    info.update(run=run.name,pbf=pbf.name,vertices=len(nodes),components=len(c),
                baseline_100m='PASS',topology_complete=info['unresolved_ways']==0)
    (out/'audit.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print(json.dumps(info,indent=2),out)


if __name__=='__main__':
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=root/'data')
    parser.add_argument('--run',type=Path)
    parser.add_argument('--pbf',type=Path)
    args = parser.parse_args()
    data = args.data/'processed'
    folder = data/'pedestrian_routing'
    run = args.run or max((f.parent for f in folder.glob('*/run.json')
        if json.loads(f.read_text())['checks']=='PASS'),key=lambda x:x.name)
    meta = json.loads((run/'run.json').read_text())
    if (meta['args']['snap'],meta['args']['limit'])!=(100,500):
        parser.error('Select a 100 m / 500 m run using --run')
    files = list((args.data/'raw/osm').glob('*.osm.pbf'))
    if not args.pbf and len(files)!=1:
        parser.error('Select a PBF file using --pbf')
    out = data/'network_audit'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print(out,flush=True)
    audit(run,data,args.pbf or files[0],out)
