"""S10. Degree-based intervals under missing nominations."""
import numpy as np
import pandas as pd
from exact import R,law
from graph import costs,load_counts


def study(peer,reps=4096,seed=20261226):
    rng=np.random.default_rng(seed)
    n=len(peer)
    s,prob,_=law(peer)
    cdf=np.r_[0.,prob.cumsum()]
    def rejection(delta,cut):
        left=np.searchsorted(s,20*(-cut-delta*n),side='left')
        right=np.searchsorted(s,20*(cut-delta*n),side='right')
        return cdf[left]+cdf[-1]-cdf[right]
    active=np.flatnonzero(peer>=0)
    tie=rng.permutation(active)
    loads=load_counts(peer)
    hub=tie[np.argsort(-loads[peer[tie]],kind='stable')]
    budgets=list(range(128,769,128))
    q=costs(peer).sum()
    rows=[['complete',0,reps,seed,100*rejection(0,R(q)),2*R(q)/n,2*R(q)/n,2*R(q)/n,
           100*rejection(.25,R(q)),100*rejection(.25,R(q)),0.]]
    records={}
    for _ in range(reps):
        X,Z=2*rng.integers(2,size=(2,n),dtype=np.int8)-1
        Z[active]=X[peer[active]]
        D=14*Z+X
        total=D.sum()/20
        uniform=rng.permutation(active)
        for mask,order in [('hub',hub),('uniform',uniform)]:
            visible=peer.copy()
            for b in budgets:
                visible[order[:b]]=-1
                Q=costs(visible).sum()
                cut=R(Q)+2*b
                pool=D[visible<0]
                z=np.partition(pool,[b-1,len(pool)-b])
                radius=R(Q-b)+b
                lo=total-z[-b:].sum()/20-radius
                hi=total-z[:b].sum()/20+radius
                # For delta in {-.25,.25} the retained total moves by (n-b)*delta.
                shift=np.array([-.25,.25])
                trim_hit=((lo+(n-b)*shift>0)|(hi+(n-b)*shift<0))
                count_hit=np.abs(total+n*shift)>cut
                gain=(trim_hit.astype(int)-count_hit).mean()
                base=rejection(.25,cut)
                records.setdefault((mask,b),[]).append([
                    100*rejection(0,R(Q)),2*R(Q)/n,2*cut/n,(hi-lo)/n,100*base,100*(base+gain)])
    for (mask,b),obs in records.items():
        a=np.array(obs)
        rows.append([mask,b,reps,seed,*a.mean(0),a[:,-1].std(ddof=1)/np.sqrt(reps)])
    return pd.DataFrame(rows,columns=['deletion','b','reps','seed','naive_miss_pct','naive_length',
                                      'count_length','trim_length','count_power_pct','trim_power_pct','se_pp'])
