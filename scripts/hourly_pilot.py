"""Hourly pilot on the v1 subset with interpretable non-holiday schedules."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import geopandas as gp
from parallel5 import load_graph
from routing5 import search

# Only patterns observed in v1, evaluated Wednesday and Sunday, local time.
SCHEDULE = {
    "24/7": ("WS", 0, 24),
    "Fr-Su,PH 08:00-18:00": ("S", 8, 18),
    "Mo 00:00-24:00": ("", 0, 24),
    "Mo,We-Su 07:00-17:00, Tu off": ("WS", 7, 17),
    "Mo-Fr 09:00-17:00": ("W", 9, 17),
    "Mo-Su 18:00-23:00": ("WS", 18, 23),
    "Mo-Fr 06:00-18:00": ("W", 6, 18),
}

def is_open(value, day, hour):
    days, start, end = SCHEDULE[value]
    return day in days and start <= hour < end

def run(root, services, output):
    graph = load_graph(root)
    pop, sites = [gp.read_parquet(root/(k+'.parquet')).reset_index(drop=True)
                  for k in ('origins','sites')]
    schedules = pd.read_parquet(services, columns=['osm_key','service','opening_hours'])
    sites = sites[['osm_key','service','node','gap_m']].merge(schedules, validate='1:1')
    if len(sites) != len(schedules) or len(sites) != 1887 or len(pop) != 468877:
        raise ValueError('Expected matching v1 data')
    rows = []
    for kind, weight in [('park','total'), ('school','age_05')]:
        group = sites[sites.service == kind]
        known = group[group.opening_hours.isin(SCHEDULE)]
        print(kind, len(known), 'unmatched', sum(known.node < 0))
        cache = {}
        for day in 'WS':
            for hour in range(24):
                active = known[known.opening_hours.map(lambda s: is_open(s, day, hour))]
                key = tuple(active.index)
                if key not in cache:
                    best = search(graph, zip(active.node, active.gap_m), 500)
                    distance = pop.node.map(best) + pop.gap_m
                    cache[key] = pop.loc[distance <= 500, weight].sum()
                rows.append((kind, day, hour, len(known), len(active), cache[key]))
    pd.DataFrame(rows, columns=['service','day','hour','known','open','reachable_weight']).to_csv(output,index=False)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','services','output'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))

