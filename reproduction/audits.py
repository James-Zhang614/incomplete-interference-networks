"""Table 1. Half-sample audit, preserving certified-clean identities (S5)."""
import numpy as np
import pandas as pd
from scipy.stats import hypergeom


def upper(n,a,observed):
    h,idx=np.unique(observed,return_inverse=True)
    lo=h.copy()
    hi=n-a+h+1
    while np.any(hi-lo>1):
        mid=(lo+hi)//2
        ok=hypergeom.cdf(h,n,mid,a)>.01
        lo,hi=np.where(ok,mid,lo),np.where(ok,hi,mid)
    if not np.all((hypergeom.cdf(h,n,lo,a)>.01)&
                  ((lo==n)|(hypergeom.cdf(h,n,hi,a)<=.01))):
        raise ArithmeticError('Audit count inversion failed')
    return lo[idx]


def lower(n,U,h,values,free,protected):
    # Sort scores from largest to smallest, deleting U-h unaudited rows.
    ix=np.argsort(-values,axis=1)
    take=lambda z: np.take_along_axis(z,ix,axis=1)
    counts=take(free)
    retained=np.minimum(counts,np.maximum(counts.cumsum(1)-(U-h)[:,None],0))+take(protected)
    m=n-U
    if np.any(retained.sum(1)!=m):
        raise ArithmeticError('Wrong number of rows')
    val=take(values)
    s=np.minimum(.49,np.sqrt(2*np.log(50)/np.maximum(m,1))/.4)
    lo,hi=-np.ones(len(h)),np.ones(len(h))
    for _ in range(42):
        r=.5*(lo+hi)
        terms=np.log1p(s[:,None]*(val-r[:,None]))
        reject=(retained*terms).sum(1)>np.log(50)
        lo,hi=np.where(reject,r,lo),np.where(reject,hi,r)
    return (m*lo-U)/n


def trial(n,b,reps,rng):
    a=n//2
    sign=2*rng.integers(2,size=reps)-1
    pos=(sign>0)+rng.binomial(n-b-1,.5,size=reps)
    h=rng.hypergeometric(b,n-b,a,size=reps)
    high=rng.hypergeometric(b//2,b//2,h)
    clean=rng.hypergeometric(pos,n-b-pos,a-h)
    U=upper(n,a,h)
    zero=np.zeros_like(h)
    val=np.column_stack([zero-.38,zero+.38,.70*sign-.04,.70*sign+.04])
    free=np.column_stack([n-b-pos-(a-h-clean),pos-clean,b//2-h+high,b//2-high])
    protected=np.column_stack([a-h-clean,clean,zero,zero])
    lo,hi=lower(n,U,h,val,free,protected),-lower(n,U,h,-val,free,protected)
    shift=(n-U)/n*3/np.sqrt(n)
    power=np.mean([(lo+d>0)|(hi+d<0) for d in [shift,-shift]],axis=0)
    return (hi-lo).mean(),100*power.mean(),100*power.std(ddof=1)/np.sqrt(reps)


def audits(seed=20261224,reps=8192):
    rng=np.random.default_rng(seed)
    rows=[]
    refs=[(.312,70.45,.33),(.415,14.75,.26),(.598,.19,.03),
          (.140,93.85,.18),(.189,37.66,.30),(.280,.59,.06),
          (.064,98.68,.09),(.087,60.34,.26),(.132,2.39,.12)]
    for n in [256,1024,4096]:
        for k in [.5,1,2]:
            b=int(k*np.sqrt(n))
            ans=trial(n,b,reps,rng)
            rows.append([n,b,reps,seed,*ans,*refs[len(rows)]])
    return pd.DataFrame(rows,columns=['n','b','pairs','seed','length','power_pct','se_pp',
                                      'paper_length','paper_power_pct','paper_se_pp'])
