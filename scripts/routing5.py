"""Reverse adjacency and bounded single-process search."""
import heapq
import numpy as np
import shapely as sh


def graph(roads):
    xy, owner = sh.get_coordinates(roads.geometry.array, return_index=True)
    nodes, idx = np.unique(xy, axis=0, return_inverse=True)
    idx = idx.ravel()
    i = np.flatnonzero((owner[:-1] == owner[1:]) & (idx[:-1] != idx[1:]))
    tag = roads["oneway:foot"].fillna("no").str.lower().to_numpy()[owner[i]]
    if not np.isin(tag, ["yes", "1", "true", "-1", "no", "0", "false"]).all():
        raise ValueError("Unsupported oneway:foot")
    f, b = i[tag != "-1"], i[~np.isin(tag, ["yes", "1", "true"])]
    # Reverse every permitted arc for searches starting at destinations.
    src = idx[np.r_[f+1, b]]
    dst = idx[np.r_[f, b+1]]
    order = src.argsort(kind="stable")
    weight = np.linalg.norm(nodes[src] - nodes[dst], axis=1)
    ptr = np.r_[0, np.bincount(src, minlength=len(nodes)).cumsum()]
    return nodes, (ptr, dst[order], weight[order])


def snap(frame, tree, cap):
    frame = frame.copy()
    node = np.full(len(frame), -1)
    gap = np.full(len(frame), np.inf)
    (row, col), d = tree.query_nearest(frame.geometry.array, max_distance=cap,
                                       return_distance=True)
    # Smallest vertex ID wins equal-distance ties.
    node[row] = len(tree)
    np.minimum.at(node, row, col)
    gap[row] = d
    frame["node"], frame["gap_m"] = node, gap
    return frame


def search(csr, seeds, limit):
    ptr, dst, weight = csr
    best, queue = {}, []
    for v, d in seeds:
        if v >= 0 and d <= limit and d < best.get(v, np.inf):
            best[v] = d
            heapq.heappush(queue, (d, v))
    while queue:
        d, v = heapq.heappop(queue)
        if d != best[v]:
            continue
        for i in range(ptr[v], ptr[v+1]):
            u, alt = int(dst[i]), d + float(weight[i])
            if alt <= limit and alt < best.get(u, np.inf):
                best[u] = alt
                heapq.heappush(queue, (alt, u))
    return best


def classify(pop, best, limit, unresolved):
    dist = pop.node.map(best).fillna(np.inf).to_numpy() + pop.gap_m.to_numpy()
    return np.where(dist <= limit, "yes",
                    np.where((pop.node < 0) | unresolved, "unknown", "no"))
