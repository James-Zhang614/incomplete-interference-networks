"""S8. Integer sign-sum distribution with arbitrary-precision integer multiplicities."""
import numpy as np
import pandas as pd
from gmpy2 import mpz

R=lambda x: np.sqrt(2*3.68888*x)


def law(peer,keep=None):
    if keep is None:
        keep=np.ones(len(peer),bool)
    a=keep.astype(int)+14*np.bincount(peer[keep&(peer>=0)],minlength=len(peer))
    a=np.r_[a[a>0],np.full(np.sum(keep&(peer<0)),14)]
    # Pack polynomial coefficients in a Python integer. Each field has > len(a)
    # bits so no carries between coefficients are possible. Group equal factors.
    from math import comb
    width=(len(a)+8)//8
    groups,counts=np.unique(a,return_counts=True)
    if int(a.sum())*width>100000000:
        raise ValueError('Use a smaller graph for this exact calculation')
    # Sparse partial counts are faster for the many repeated small coefficients.
    # Multiply the groups in order with small support first.
    import heapq
    queue=[]
    for x,m in zip(groups.tolist(),counts.tolist()):
        buf=bytearray((m*x+1)*width)
        for j in range(m+1):
            i=j*x*width
            buf[i:i+width]=comb(m,j).to_bytes(width,'little')
        heapq.heappush(queue,(len(buf),mpz.from_bytes(buf,'little')))
    while len(queue)>1:
        _,l=heapq.heappop(queue)
        _,r=heapq.heappop(queue)
        z=l*r
        heapq.heappush(queue,((z.bit_length()+7)//8,z))
    buf=queue[0][1].to_bytes((int(a.sum())+1)*width,'little')
    tot=1<<len(a)
    counts=[mpz.from_bytes(buf[i:i+width],'little') for i in range(0,len(buf),width)]
    if sum(counts)!=tot or counts!=counts[::-1]:
        raise ArithmeticError('Invalid sign law')
    signed=2*np.arange(len(counts))-a.sum()
    # Choose the smallest integral threshold with two-sided size <= .05.
    tail=0
    for s,c in zip(signed[::-1],reversed(counts)):
        if 40*(tail+c)>tot:
            break
        tail+=c
    return signed,np.array([float(c/tot) for c in counts]),int(s)


def power(s,p,r,n):
    return np.array([100*p[np.abs(2*s+j*n)>2*r].sum() for j in range(11)])


def full(peer,Q):
    s,p,r=law(peer)
    rows=[]
    for name,cut in [('Law',r),('Optimal',20*R(Q))]:
        for j,pct in enumerate(power(s,p,cut,len(peer))):
            rows.append([name,j/40,2*cut/(20*len(peer)),pct])
    return pd.DataFrame(rows,columns=['method','shift','length','power_pct']),r
