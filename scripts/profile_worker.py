"""One record per Python partition. Local processes use the same read-only CSR."""
import os
import time
from functools import lru_cache


@lru_cache(maxsize=1)
def open_graph(path):
    from parallel5 import load_graph
    return load_graph(path)


def partition(iterator):
    from pyspark import TaskContext
    context=TaskContext.get()
    yield execute(next(iterator),context.partitionId(),context.stageId(),
                  context.taskAttemptId(),context.attemptNumber())


def execute(job,partition_id=-1,stage=-1,task=-1,attempt=0):
    clock=time.perf_counter
    start=clock()
    path,kind,seeds,limit,mode=job
    row=dict(pid=os.getpid(),partition=partition_id,stage=stage,task=task,attempt=attempt,
             service=kind,source_count=len(seeds),started=time.time(),cached=False,
             open_s=0.,search_s=0.,pack_s=0.,vertices=0,payload_bytes=0)
    arrays=None
    if mode!='empty':
        before=open_graph.cache_info().hits
        graph=open_graph(path)
        row['cached']=open_graph.cache_info().hits>before
        row['open_s']=clock()-start
        if mode!='open':
            import numpy as np
            from routing5 import search
            t=clock()
            best=search(graph,seeds,limit)
            row['search_s']=clock()-t
            row['vertices']=len(best)
            if mode!='count':
                t=clock()
                dtype=np.int64 if mode=='original' else np.int32
                arrays=(np.fromiter(best,dtype),np.fromiter(best.values(),np.float64))
                row['pack_s']=clock()-t
                row['payload_bytes']=sum(x.nbytes for x in arrays)
    row['worker_s']=clock()-start
    return row,arrays
