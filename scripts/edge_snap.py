"""Split bidirectional straight segments at projected origin and site positions."""
import numpy as np
import shapely as sh


def segments(xy,csr):
    ptr,dst,w = csr
    src = np.repeat(np.arange(len(xy)),np.diff(ptr))
    code = src*len(xy)+dst
    if not np.array_equal(np.sort(code),np.sort(dst*len(xy)+src)):
        raise ValueError("Only symmetric pedestrian networks supported")
    np.testing.assert_allclose(w,np.linalg.norm(xy[src]-xy[dst],axis=1),rtol=1e-10)
    keep = src<dst
    return np.column_stack((src[keep], dst[keep]))


def project(xy,edges,points,cap=100):
    lines = sh.linestrings(xy[edges])
    tree = sh.STRtree(lines)
    chosen = np.full(len(points),len(lines),dtype=np.int64)
    for start in range(0,len(points),25000):
        (i,j),_ = tree.query_nearest(points[start:start+25000],max_distance=cap,return_distance=True)
        np.minimum.at(chosen,start+i,j)
    ok = chosen<len(lines)
    chosen[~ok] = -1
    gap = np.full(len(points),np.inf)
    pos = np.full(len(points),np.nan)
    selected = lines[chosen[ok]]
    gap[ok] = sh.distance(points[ok],selected)
    pos[ok] = sh.line_locate_point(selected,points[ok])
    return chosen,gap,pos


def split(xy,edges,chosen,pos):
    lengths = np.linalg.norm(xy[edges[:,0]]-xy[edges[:,1]],axis=1)
    ids = np.full(len(pos),-1,dtype=np.int64)
    ok = np.flatnonzero(chosen>=0)
    e = chosen[ok]
    t = np.clip(pos[ok],0,lengths[e])
    ids[ok] = np.where(t==0,edges[e,0],edges[e,1])
    mid = (t>0)&(t<lengths[e])
    index = np.flatnonzero(mid)
    order = index[np.lexsort((t[mid],e[mid]))]
    k,d = e[order],t[order]
    # Coincident projections are connected by zero-length arcs.
    virtual = len(xy)+np.arange(len(order))
    ids[ok[order]] = virtual
    first = np.flatnonzero(np.diff(k,prepend=-1))
    last = np.flatnonzero(np.diff(k,append=-1))
    left,right = edges.T.copy()
    weight = lengths.copy()
    tail = right[k].copy()
    tail_cost = lengths[k]-d
    if len(k):
        right[k[first]] = virtual[first]
        weight[k[first]] = d[first]
        same = np.flatnonzero(k[:-1]==k[1:])
        tail[same] = virtual[same+1]
        tail_cost[same] = d[same+1]-d[same]
    u,v,w = np.r_[left,virtual],np.r_[right,tail],np.r_[weight,tail_cost]
    src = np.r_[u,v]
    sort = np.argsort(src,kind='stable')
    ptr = np.r_[0,np.bincount(src,minlength=len(xy)+len(order)).cumsum()]
    return ids,(ptr,np.r_[v,u][sort],np.r_[w,w][sort])


def self_test():
    from routing5 import search
    xy = np.array([[0.,0.],[1000.,0.],[1000.,200.]])
    edges = np.array([[0,1],[1,2]])
    points = sh.points([[250,10],[650,90],[650,0],[1000,0],[1000,100],[100,101]])
    chosen,gap,pos = project(xy,edges,points)
    ids,csr = split(xy,edges,chosen,pos)
    best = search(csr,[(ids[1],gap[1])],500)
    np.testing.assert_allclose([best[ids[0]]+gap[0],best[ids[2]],best[ids[3]]],[500,90,440])
    assert ids[-1]==-1 and ids[4] not in best
    split(xy,edges,np.array([-1]),np.array([np.nan]))
