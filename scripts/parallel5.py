"""Partition destinations, keeping the entire reverse network visible."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from routing5 import search


def load_graph(folder):
    return tuple(np.load(folder / (key + ".npy"), mmap_mode="r")
                 for key in ("ptr", "dst", "weight"))


def task(args):
    folder, seeds, limit = args
    return search(load_graph(folder), seeds, limit)


def partitions(seeds, n, mode, ptr):
    order = np.arange(len(seeds))
    if mode == "random":
        np.random.default_rng(42).shuffle(order)
    elif mode == "balanced":
        def cost(v):
            return 1 + int(ptr[v+1] - ptr[v]) if v >= 0 else 1
        bins = [[] for _ in range(n)]
        loads = [0] * n
        for v, d in sorted(seeds, key=lambda s: -cost(s[0])):
            j = min(range(n), key=loads.__getitem__)
            bins[j].append((v, d))
            loads[j] += cost(v)
        return [b for b in bins if b]
    else:
        order = np.argsort([v for v, _ in seeds], kind="stable")
    return [[seeds[i] for i in chunk] for chunk in np.array_split(order, n) if len(chunk)]


def reduce_min(parts):
    result = {}
    for part in parts:
        for v, d in part.items():
            result[v] = min(result.get(v, np.inf), d)
    return result


def parallel(folder, seeds, limit, workers, mode, spark=None):
    groups = partitions(seeds, 2 * workers, mode, load_graph(folder)[0])
    if not groups:
        return {}
    if spark is not None:
        # Local Spark executors share the same absolute filesystem paths.
        return dict(spark.parallelize([(folder, g, limit) for g in groups], len(groups))
                    .flatMap(lambda x: list(task(x).items())).reduceByKey(min).collect())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return reduce_min(pool.map(task, [(folder, g, limit) for g in groups]))
