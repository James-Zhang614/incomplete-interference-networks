"""Fixed design of the friendship experiment: nominations, deletions, incidence matrices, optimal fractional weights."""

import os, numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

HERE = os.path.dirname(os.path.abspath(__file__))
n = 4039


def edges():
    return np.loadtxt(os.path.join(HERE, "data", "facebook_edges.txt"), dtype=np.int64)


def nominations(seed=9817, prob=0.75):
    """Each vertex nominates one recorded friend with probability .75, a friend being chosen with probability proportional to sqrt(degree)."""
    E = edges()
    up = [[] for _ in range(n)]
    dn = [[] for _ in range(n)]
    for u, v in E:
        up[u].append(v)
        dn[v].append(u)
    nb = [np.array(sorted(a) + sorted(b)) for a, b in zip(up, dn)]
    sd = np.sqrt(np.array([len(x) for x in nb], float))
    r = np.random.default_rng(seed)
    a = r.random(n) < prob
    u = r.random(n)
    p = -np.ones(n, np.int64)
    for i in np.flatnonzero(a):
        c = np.cumsum(sd[nb[i]])
        p[i] = nb[i][min(np.searchsorted(c / c[-1], u[i], side="right"), len(nb[i]) - 1)]
    return p


def hub_order(p, seed=707):
    act = np.flatnonzero(p >= 0)
    k = np.bincount(p[act], minlength=n)
    o = act[np.random.default_rng(seed).permutation(len(act))]
    return o[np.argsort(-k[p[o]], kind="stable")]


def incidence(p, keep=None):
    """rows x sources (own signs X_0..X_{n-1}); the private inputs W_i are redundant because each row reads its own sign"""
    keep = np.ones(n, bool) if keep is None else keep
    r = np.flatnonzero(keep)
    rr = np.concatenate([r, r[p[r] >= 0]])
    cc = np.concatenate([r, p[r[p[r] >= 0]]])
    pos = -np.ones(n, np.int64)
    pos[r] = np.arange(len(r))
    A = sp.csr_matrix((np.ones(len(rr)), (pos[rr], cc)), shape=(len(r), n))
    A.data[:] = 1
    return A, r


def degree_weights(A):
    d = np.asarray(A.sum(0)).ravel()
    B = A.tocsr()
    return 1 / np.maximum.reduceat(d[B.indices], B.indptr[:-1])


def optimal_weights(A, tol=2e-6, maxit=200000):
    """minimise sum 1/w subject to A'w<=1, with a duality certificate"""
    A = A.tocsr()
    At = A.T.tocsr()
    y = np.asarray(A.sum(0)).ravel() ** 2
    ip = A.indptr[:-1]
    best = (np.inf, None)
    lo = 0
    for it in range(maxit):
        ay = A @ y
        v = 1 / np.sqrt(ay)
        s = At @ v
        if it % 10 == 0:
            f = np.maximum(1, np.maximum.reduceat(s[A.indices], ip)) * (1 + 2e-11)
            w = v / f
            c = (1 / w).sum()
            if c < best[0]:
                best = (c, w)
            lo = max(lo, np.sqrt(ay).sum() ** 2 / y.sum())
            if best[0] / lo - 1 < tol:
                break
        y = y * s * s
    return best[1], best[0], lo, y


def blocks(A):
    """labels of rows whose source sets are connected"""
    m = A.shape[0]
    _, lab = connected_components(sp.bmat([[None, A], [A.T, None]]))
    return np.unique(lab[:m], return_inverse=True)[1]
