import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from profile_spark import profile,sequential

if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        graph=(np.array([0,1,3,4]),np.array([1,0,2,1]),np.array([400.,400.,300.,300.]))
        for name,x in zip(('ptr','dst','weight'),graph):
            np.save(d/(name+'.npy'),x)
        groups={'park':[(0,100.)]*4,'school':[(2,0.)]*4}
        for k,seeds in groups.items():
            for limit in (500,1000):
                np.save(d/f'{k}_{limit}.npy',sequential(graph,seeds,limit)[0])
        profile(d,d/'output',groups,workers=2,warmups=0,repeats=1,probes=1)
