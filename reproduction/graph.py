"""Reconstruct the public SNAP graph and the Paper 2 nomination design (S8)."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

URL='https://snap.stanford.edu/data/facebook_combined.txt.gz'
DIGEST='125e84db872eeba443d270c70315c256b0af43a502fcfe51f50621166ad035d7'
N=4039


def graph(root,offline=False):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    path=root/URL.split('/')[-1]
    if not path.exists():
        if offline:
            raise FileNotFoundError(path)
        with urlopen(URL,timeout=60) as f:
            data=f.read()
        if hashlib.sha256(data).hexdigest()!=DIGEST:
            raise ValueError("Unexpected SNAP file version")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError("Input checksum changed")
    edges=np.loadtxt(path,dtype=int)
    if edges.shape!=(88234,2):
        raise ValueError("Unexpected graph dimensions")
    # Stable order: list both orientations, then group by source without sorting neighbours.
    a,b=np.vstack((edges,edges[:,::-1])).T
    degree=np.bincount(a,minlength=N)
    adj=np.split(b[a.argsort(kind="stable")],degree.cumsum()[:-1])
    rng=np.random.default_rng(9817)
    active=rng.random(N)<.75
    u=rng.random(N)
    peer=np.full(N,-1)
    for i in np.flatnonzero(active):
        cum=np.sqrt(degree[adj[i]]).cumsum()
        peer[i]=adj[i][np.searchsorted(cum,u[i]*cum[-1])]
    return peer


def incidence(peer,keep=None):
    ids=np.arange(len(peer)) if keep is None else np.flatnonzero(keep)
    j=peer[ids]
    use=j>=0
    row=np.arange(len(ids))
    cols=np.r_[ids,j[use]]
    return coo_matrix((np.ones(len(cols)),(np.r_[row,row[use]],cols)),
                      shape=(len(ids),len(peer))).tocsr()


def weights(A):
    # Iteration and a posteriori primal-dual gap from Section S8.1.
    y=np.asarray(A.sum(axis=0)).ravel()**2
    for it in range(10000):
        v=1/np.sqrt(A@y)
        loads=A.T@v
        w=v/np.maximum(1,np.maximum.reduceat(loads[A.indices],A.indptr[:-1]))
        high=(1/w).sum()
        low=np.sqrt(A@y).sum()**2/y.sum()
        if high-low<high*1.e-7:
            if (A.T@w).max()>1+1.e-10:
                raise ArithmeticError('Infeasible weights')
            return w,low,high
        y*=loads**2
    raise ArithmeticError('Primal-dual gap too large')


def components(peer):
    return connected_components(incidence(peer),directed=False)[1]


def load_counts(peer):
    return np.bincount(peer[peer>=0],minlength=len(peer))


def costs(peer):
    d=load_counts(peer)+1
    return np.maximum(d,np.where(peer>=0,d[peer],1))
