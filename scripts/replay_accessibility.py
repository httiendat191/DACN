"""Replay sequential accessibility on a cached graph with a verified subset of sites."""
import argparse
from pathlib import Path
import geopandas as gpd
import pandas as pd
import numpy as np
from chapter05 import nearby, summarize
from routing5 import search


def replay(run, services, output):
    pop = gpd.read_parquet(run / "origins.parquet")
    sites = gpd.read_parquet(run / "sites.parquet").set_index("osm_key", verify_integrity=True)
    keep = gpd.read_parquet(services).set_index("osm_key", verify_integrity=True)
    selected = sites.loc[keep.index]
    if (selected.crs != keep.crs or not selected.geometry.geom_equals(keep.geometry).all()
            or not selected.service.equals(keep.service)):
        raise ValueError("Cached site geometry or service differs")
    print("Excluded", sites.index.difference(keep.index).tolist())
    graph = tuple(np.load(run / f"{name}.npy") for name in ("ptr", "dst", "weight"))
    idx = pop.node.to_numpy()
    tables = []
    for kind, weight in (("park", "total"), ("school", "age_05")):
        sub = selected[selected.service == kind]
        linked = sub[sub.node >= 0]
        missing = sub[sub.node < 0]
        for radius in (300, 500, 800, 1000):
            best = search(graph, list(zip(linked.node, linked.gap_m)), radius)
            dist = np.full(len(graph[0])-1, np.inf)
            dist[list(best)] = list(best.values())
            yes = (idx >= 0) & (dist[idx] + pop.gap_m.to_numpy() <= radius)
            unknown = (idx < 0) | nearby(pop, missing.geometry.array, radius)
            labels = np.where(yes, "yes", np.where(unknown, "unknown", "no"))
            old = pop[f"{kind}_{radius}"].to_numpy()
            np.testing.assert_array_equal(yes & (old != "yes"), False)
            table = summarize(pop, labels, weight, kind, "osm_edge").assign(limit_m=radius)
            tables.append(table)
            city = table.iloc[-1]
            print(kind, radius, (old != labels).sum(), *(round(100*city[k]/city.total, 5)
                  for k in ("yes", "no", "unknown")), round(100*city.deficit_high, 5),
                  round(pop.loc[(old == "yes") & ~yes, weight].sum(), 2))
    pd.concat(tables).to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "services", "output"):
        parser.add_argument(arg, type=Path)
    replay(**vars(parser.parse_args()))
