"""Full-network adaptive power at delta=.15. Equations (10)-(11) and S8.4.
Specialised to the noiseless additive design, with no hidden nominations.
"""
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from graph import components

GAMMA=np.r_[0.,np.geomspace(.0001,.2,91)]
STATES=np.array([-.75,-.65,.65,.75])


def folds(peer,rule='nearest'):
    labels=components(peer)
    sizes=np.bincount(labels)
    order=np.random.default_rng(11).permutation(len(sizes))
    ends=sizes[order].cumsum()
    breaks=[np.argmin(abs(ends-f*len(peer)))+1 for f in [.02,.08,.30]]
    if rule=='reach':
        breaks=[np.searchsorted(ends,f*len(peer))+1 for f in [.02,.08,.30]]
    elif rule!='nearest':
        raise ValueError(rule)
    ids=np.empty(len(sizes),int)
    ids[order]=np.searchsorted(breaks,np.arange(len(order)),side='right')
    return ids[labels]


def draw(peer,fold,seed,size):
    rng=np.random.default_rng(seed)
    x,z=2*rng.integers(2,size=(2,size,len(peer)),dtype=np.int8)-1
    z[:,peer>=0]=x[:,peer[peer>=0]]
    # At least three distinct (X,Z) pairs give full column rank. In this
    # noiseless design D = delta + .05 X + .70 Z, so least squares with an
    # intercept recovers those slopes exactly on the first and all larger
    # training sets. Abort if this shortcut would not be valid on a draw.
    code=((x+1)//2+(z+1)).astype(np.int8)
    early=code[:,fold==0]
    if np.any(sum(np.any(early==i,axis=1).astype(int) for i in range(4))<3):
        raise ArithmeticError('Rank deficient first fold')
    return code


def rho(s,k):
    return np.clip(1-(.2-s)/k,0,1) if k else np.zeros_like(s)


def small_grid(k,ratio):
    knots=np.array([-1.,-.95,.2-k,.2,1.]) if k else np.array([-1.,-.95,1.])
    q=lambda a:np.maximum(.05,1+a+k*rho(a,k))
    # Include all stake and slope changes, subdivide on the q scale.
    levels=np.r_[np.geomspace(.05,2+k,60),ratio]
    s=np.unique(np.r_[knots,np.interp(levels,q(knots)[1:],knots[1:])])
    return s,q(s)


def kernel(w,train,s,lam,k,delta,main):
    # Each observation can only take four joint sign patterns. Aggregate
    # corresponding log contributions with matrix multiplication.
    wt=w[:,None]
    remove=(train[:,None]*rho(s,k) if not main else train[:,None]*bool(k))
    def evaluate(v):
        u=(delta-s+(1-remove)*v)*lam/wt
        f=wt*np.log1p(u)
        return np.hstack([f,wt*np.log1p(-u)]) if main else f
    base=evaluate(STATES[0])
    ix=np.flatnonzero(~train) if main and k else np.arange(len(w))
    return base.sum(0),ix,[(evaluate(v)-base)[ix] for v in STATES[1:]]


def apply(c,op):
    base,ix,parts=op
    a=c[:,ix]
    return base+sum((a==j).astype(float)@K for j,K in enumerate(parts,1))


def chord_min(plus,minus,grid,m,C):
    # For each cell choose a nonnegative dual multiplier at its midpoint.
    # Any such choice yields a lower bound. Minimise the log mixture of
    # the two chords plus that linear term exactly on the entire cell.
    mid=(grid[1:]+grid[:-1])*.5
    best=np.full((len(C),len(mid)),-np.inf)
    gamma=np.zeros_like(best)
    cost=np.zeros_like(best)
    for g,c in zip(GAMMA,C.T):
        value=c[:,None]+g*m*mid
        mask=value>best
        np.copyto(best,value,where=mask)
        np.copyto(gamma,g,where=mask)
        np.copyto(cost,c[:,None],where=mask)
    p=plus[:,:-1]+np.log(.8)
    r=minus[:,:-1]+np.log(.2)
    dp=np.diff(plus,axis=1)
    dr=np.diff(minus,axis=1)
    step=gamma*m*np.diff(grid)
    pi=(dr+step)/(dr-dp)
    safe=np.clip(pi,1.e-15,1-1.e-15)
    t=np.clip((p-r-np.log(safe/(1-safe)))/(dr-dp),0,1)
    t=np.where(pi>=1,0.,np.where(pi<=0,1.,t))
    return np.min(np.logaddexp(p+t*dp,r+t*dr)+cost+gamma*m*grid[:-1]+step*t,axis=1)


class Product:
    def __init__(self,weights,fold,lam,k,delta):
        self.main=np.flatnonzero(.95*weights>=lam*(2+k))
        self.s=np.unique(np.round(np.r_[np.linspace(-1,1,81),delta+np.linspace(-.04,.04,21)],10))
        self.op=kernel(weights[self.main],fold[self.main]>0,self.s,lam,k,delta,True)
        h=np.floor(np.log2(1/weights)).astype(int)
        h[self.main]=-1
        self.small=[]
        for key in np.unique(h[h>=0]):
            ix=np.flatnonzero(h==key)
            w=weights[ix]
            cutoff=.95*w.min()/lam
            s,q=small_grid(k,cutoff)
            local=np.minimum(lam,.95*w.min()/q)
            op=kernel(w,fold[ix]>0,s,local,k,delta,False)
            loss=w.sum()*(np.diff(q)/q[:-1])**2/8
            loss[q[1:]<=cutoff]=0.
            err=np.maximum(np.r_[loss,0],np.r_[0,loss])
            self.small.append((ix,op,err,len(ix)*s[:,None]*GAMMA))

    def __call__(self,c):
        C=np.zeros((len(c),len(GAMMA)))
        for ix,op,err,penalty in self.small:
            v=apply(c[:,ix],op)-err
            # Split into chunks to bound peak memory.
            for i in range(0,len(v),64):
                C[i:i+64]+=(v[i:i+64,:,None]+penalty).min(1)
        pos,neg=np.split(apply(c[:,self.main],self.op),2,axis=1)
        return chord_min(pos,neg,self.s,len(self.main),C)


def adaptive(peer,w,groups=64,size=256,seed=20261225,rule='nearest'):
    fold=folds(peer,rule)
    lam=np.sqrt(2*3.68888/(1/w).sum())
    seeds=np.random.SeedSequence(seed).spawn(groups)
    draws=[draw(peer,fold,ss,size) for ss in seeds]
    powers=np.zeros((groups,size),bool)
    for direction in [1,-1]:
        mixture=np.full((groups,size),-np.inf)
        for k,prior in [(0,.2),(.8,.8)]:
            for j in range(3):
                product=Product(w,fold,lam*3**j,k,direction*.15)
                for i,c in enumerate(draws):
                    val=product(c if direction==1 else 3-c)
                    mixture[i]=np.logaddexp(mixture[i],np.log(prior/3)+val)
        powers|=mixture>np.log(40)
    rate=powers.mean(1)*100
    return pd.DataFrame([dict(split=rule,shift=.15,groups=groups,draws_per_group=size,seed=seed,
                              first_fold=int((fold==0).sum()),power_pct=rate.mean(),
                              se_pp=rate.std(ddof=1)/np.sqrt(groups),paper_pct=75.885,paper_se_pp=.336)])
