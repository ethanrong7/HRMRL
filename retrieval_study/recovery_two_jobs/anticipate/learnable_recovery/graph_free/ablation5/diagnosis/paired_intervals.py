"""Paired conditional reset intervals using shared reset-index counts across all actors."""
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k]="1"
from collections import Counter,defaultdict
import numpy as np

METRICS=("low","lean","both","win","cleared","progress","advance")
NBOOT=10000
SEED=1963122473
KEYS=defaultdict(lambda: np.zeros((100,1+len(METRICS))))
ROOTS={}


def add(d,r,name,label,lag,pair,cell_shards):
    """Retain all original starts and use ratio aggregation for entered cohorts."""
    if label not in ("paired","native_win","native_fail"):
        return
    assert d["n"]==20 and d["eval_seed"]==24122370
    i=(d["task"]-1)*20+r["episode"]
    assert ROOTS.setdefault(i,r["reset_seed"])==r["reset_seed"]
    if pair["advance_n"]!=1:
        return
    scale=1.0/cell_shards
    keys=KEYS[name,label,lag]
    keys[i,0]+=scale
    for j,k in enumerate(METRICS,1):
        keys[i,j]+=(pair["a_"+k]-pair["b_"+k])*scale


def rows():
    assert len(set(ROOTS.values()))==100
    draws=np.concatenate([np.random.default_rng([SEED,24122370,t,0,20]).multinomial(
        20,np.full(20,.05),NBOOT) for t in range(1,6)],axis=1).astype(np.float64)
    out=[]
    for (name,label,lag),x in sorted(KEYS.items()):
        count=x[:,0].sum()
        original=x[:,1:].sum(axis=0)/count
        sums=draws@x
        assert sums[:,0].min()>0
        low,high=np.percentile(sums[:,1:]/sums[:,:1],[2.5,97.5],axis=0)
        for i,k in enumerate(METRICS):
            if k=="cleared" and lag!=50:
                continue
            out.append(dict(comparator=name,cohort=label,lag=lag,measure=k,
                            eligible_share=round(count/(15*20),6),
                            difference=round(original[i],6),
                            lower95=round(low[i],6),upper95=round(high[i],6)))
    return out
