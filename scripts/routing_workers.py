"""CPU workers share immutable local memory-mapped CSR arrays."""
from functools import lru_cache
import os
import numpy as np
from parallel5 import load_graph
from routing5 import search


@lru_cache(maxsize=1)
def cached(path):
    return load_graph(path)


def solve(job):
    path,seeds,limit=job
    best=search(cached(path),seeds,limit)
    return (np.fromiter(best,np.int64),np.fromiter(best.values(),np.float64),os.getpid())


def distributed(jobs,n,engine):
    if hasattr(engine,'parallelize'):
        parts=engine.parallelize(jobs,len(jobs)).map(solve).collect()
    else:
        parts=list(engine.map(solve,jobs))
    distances=np.full(n,np.inf)
    for indexes,values,_ in parts:
        distances[indexes]=np.minimum(distances[indexes],values)
    return distances,sum(len(a) for a,_,_ in parts),len({pid for _,_,pid in parts})
