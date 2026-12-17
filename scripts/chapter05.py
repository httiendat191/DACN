"""Run from the project root. Writes only into a new run directory."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import geopandas as gp
import numpy as np
import pandas as pd
import shapely as sh

from routing5 import graph, snap, search, classify
from parallel5 import parallel


def components(csr):
    ptr, dst, _ = csr
    parent = list(range(len(ptr)-1))
    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for v in range(len(parent)):
        for i in range(ptr[v], ptr[v+1]):
            a, b = root(v), root(int(dst[i]))
            if a != b:
                parent[a] = b
    return np.array([root(i) for i in range(len(parent))])


def nearby(pop, geometries, limit):
    hit = np.zeros(len(pop), dtype=bool)
    if len(geometries):
        tree = sh.STRtree(geometries)
        for i in range(0, len(pop), 20000):
            rows, _ = tree.query(pop.geometry.array[i:i+20000], predicate="dwithin", distance=limit)
            hit[i+rows] = True
    return hit


def summarize(pop, status, weight, kind, model):
    w = pop[weight].astype(float)
    table = pd.DataFrame({k: w.where(status == k, 0.) for k in ("yes", "no", "unknown")})
    table["total"] = w
    tab = table.groupby(pop.ma_xa, dropna=False).sum()
    tab.loc["CITY"] = table.sum()
    np.testing.assert_allclose(tab.yes + tab.no + tab.unknown, tab.total, rtol=1e-10)
    den = tab.total.replace(0, np.nan)
    return tab.assign(service=kind, model=model, deficit_low=tab.no/den,
                      deficit_high=(tab.no+tab.unknown)/den).reset_index()


def run(a, spark=None):
    base = a.data
    out = a.out.resolve() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Output:", out, flush=True)
    roads = gp.read_file(base/"walk.gpkg", layer="walk_candidates")
    pop = gp.read_parquet(base/"population.parquet")
    sites = gp.read_parquet(getattr(a, "services", base/"service_candidates.parquet"))
    if not all(x.crs.to_epsg() == 32648 for x in (roads, pop, sites)):
        raise ValueError("Expected EPSG:32648")
    if sites.review_status.isin(["FP", "EXCLUDE"]).any() or sites.entrance.notna().any():
        raise ValueError("Review changed inputs or new entrance tags")
    if not (pop.total.gt(0) == pop.age_05.gt(0)).all():
        raise ValueError("Population masks differ")
    pop = pop.loc[pop.total > 0].reset_index(drop=True)
    print("Building reverse graph...", flush=True)
    nodes, csr = graph(roads)
    del roads
    for key, arr in zip(("ptr", "dst", "weight"), csr):
        np.save(out/(key+".npy"), arr)
    comp = components(csr)
    pd.DataFrame(dict(x=nodes[:,0], y=nodes[:,1], component=comp)).to_parquet(out/"nodes.parquet")
    tree = sh.STRtree(sh.points(nodes))
    print("Connecting points...", flush=True)
    pop, sites = snap(pop, tree, a.snap), snap(sites, tree, a.snap)
    del tree
    sites.to_parquet(out/"sites.parquet", index=False)
    # Recover footprints to bound possible access when gates are unknown.
    keys = sites.loc[sites.source_geometry != "Point", "osm_key"]
    footprints = {}
    for chunk in np.array_split(keys.to_numpy(), 1 + len(keys)//400):
        if not len(chunk):
            continue
        if not all(str(k)[0] in "wr" and str(k)[1:].isdigit() for k in chunk):
            raise ValueError("Unexpected polygon key")
        sql = "osm_key IN (" + ",".join("'" + k + "'" for k in chunk) + ")"
        g = gp.read_file(base/"osm.gpkg", layer="multipolygons", columns=["osm_key"], where=sql)
        if g.crs != sites.crs:
            raise ValueError("Footprint CRS mismatch")
        footprints.update(zip(g.osm_key, sh.make_valid(g.geometry.array)))
    if set(keys) - footprints.keys():
        raise ValueError("Missing original service polygons")
    meta = dict(args=vars(a), python=sys.version, system=platform.platform(),
                cpu=platform.processor(), logical_cpu=os.cpu_count(),
                versions=[gp.__version__, pd.__version__, np.__version__, sh.__version__],
                vertices=len(nodes), arcs=len(csr[1]), weak_components=len(np.unique(comp)),
                largest_component=int(np.bincount(comp).max()), origins=len(pop), sites=len(sites),
                unmatched_origins=int((pop.node < 0).sum()), unmatched_sites=int((sites.node < 0).sum()))
    tables = []
    for kind, weight in (("park", "total"), ("school", "age_05")):
        subset = sites[sites.service == kind]
        if subset.empty:
            raise ValueError(kind)
        seeds = list(zip(subset.node, subset.gap_m))
        print(kind, "sequential and parallel checks...", flush=True)
        start = time.perf_counter()
        best = search(csr, seeds, a.limit)
        stats = {"sequential_s": time.perf_counter()-start, "reached_vertices":len(best)}
        unresolved = nearby(pop, subset.geometry[subset.node < 0].array, a.limit)
        status = classify(pop, best, a.limit, unresolved)
        for mode in ("random", "spatial", "balanced"):
            start = time.perf_counter()
            other = parallel(out, seeds, a.limit, a.workers, mode, spark)
            stats[mode+"_s"] = time.perf_counter()-start
            if best.keys() != other.keys():
                raise ValueError("Reached sets differ")
            np.testing.assert_allclose(list(best.values()), [other[k] for k in best], rtol=0, atol=1e-8)
            np.testing.assert_array_equal(status, classify(pop, other, a.limit, unresolved))
        meta[kind] = stats
        shapes = [footprints.get(r.osm_key, r.geometry) for r in subset.itertuples()]
        possible = nearby(pop, shapes, a.limit)
        conservative = np.where(possible, "unknown", "no")
        for model, labels in (("proxy", status), ("gate_unknown", conservative)):
            pop[kind+"_"+model] = labels
            tables.append(summarize(pop, labels, weight, kind, model))
    pop.to_parquet(out/"origins.parquet", index=False)
    results = pd.concat(tables)
    results.to_csv(out/"summary.csv", index=False, encoding="utf-8-sig")
    city = results[results.ma_xa == "CITY"]
    meta["checks"] = "PASS"
    (out/"run.json").write_text(json.dumps(meta, default=str, indent=2), encoding="utf8")
    print(city.to_string(index=False))
    print("PASS", out)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=root/"data/processed/accessibility")
    p.add_argument("--services", type=Path, default=root/"data/validation/hcmgis/v1/services_v1.parquet")
    p.add_argument("--out", type=Path, default=root/"data/processed/pedestrian_routing")
    p.add_argument("--limit", type=float, default=500)
    p.add_argument("--snap", type=float, default=100)
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--spark", action="store_true")
    args = p.parse_args()
    if not (0 < args.snap <= args.limit < np.inf and 1 <= args.workers <= 61):
        p.error("Require 0 < snap <= limit and 1..61 workers")
    subprocess.run([sys.executable, str(root/"tests/test_chapter05.py")], check=True,
                   stdout=subprocess.DEVNULL)
    if args.spark:
        os.environ["PYSPARK_PYTHON"] = sys.executable
        from pyspark import SparkContext
        with SparkContext(master=f"local[{args.workers}]", appName="Chapter05") as sc:
            for module in ("routing5.py", "parallel5.py"):
                sc.addPyFile(str(root/"scripts"/module))
            run(args, sc)
    else:
        run(args)

