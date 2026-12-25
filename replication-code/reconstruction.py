"""Adaptive rule of the public reconstruction, reproduction/adaptive.py at commit 718b328 of
github.com/James-Zhang614/incomplete-interference-networks, with the three functions that it takes from graph.py.  Used only by
compare_reconstruction.py."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def incidence(peer, keep=None):
    ids = np.arange(len(peer)) if keep is None else np.flatnonzero(keep)
    j = peer[ids]
    use = j >= 0
    row = np.arange(len(ids))
    cols = np.r_[ids, j[use]]
    return coo_matrix(
        (np.ones(len(cols)), (np.r_[row, row[use]], cols)), shape=(len(ids), len(peer))
    ).tocsr()


def weights(A):
    y = np.asarray(A.sum(axis=0)).ravel() ** 2
    for it in range(10000):
        v = 1 / np.sqrt(A @ y)
        loads = A.T @ v
        w = v / np.maximum(1, np.maximum.reduceat(loads[A.indices], A.indptr[:-1]))
        high = (1 / w).sum()
        low = np.sqrt(A @ y).sum() ** 2 / y.sum()
        if high - low < high * 1.0e-7:
            return w, low, high
        y *= loads**2
    raise ArithmeticError("Primal-dual gap too large")


def components(peer):
    return connected_components(incidence(peer), directed=False)[1]


GAMMA = np.r_[0.0, np.geomspace(0.0001, 0.2, 91)]
STATES = np.array([-0.75, -0.65, 0.65, 0.75])


def folds(peer, rule="nearest"):
    labels = components(peer)
    sizes = np.bincount(labels)
    order = np.random.default_rng(11).permutation(len(sizes))
    ends = sizes[order].cumsum()
    breaks = [np.argmin(abs(ends - f * len(peer))) + 1 for f in [0.02, 0.08, 0.30]]
    if rule == "reach":
        breaks = [np.searchsorted(ends, f * len(peer)) + 1 for f in [0.02, 0.08, 0.30]]
    elif rule != "nearest":
        raise ValueError(rule)
    ids = np.empty(len(sizes), int)
    ids[order] = np.searchsorted(breaks, np.arange(len(order)), side="right")
    return ids[labels]


def draw(peer, fold, seed, size):
    rng = np.random.default_rng(seed)
    x, z = 2 * rng.integers(2, size=(2, size, len(peer)), dtype=np.int8) - 1
    z[:, peer >= 0] = x[:, peer[peer >= 0]]
    code = ((x + 1) // 2 + (z + 1)).astype(np.int8)
    early = code[:, fold == 0]
    if np.any(sum(np.any(early == i, axis=1).astype(int) for i in range(4)) < 3):
        raise ArithmeticError("Rank deficient first fold")
    return code


def rho(s, k):
    return np.clip(1 - (0.2 - s) / k, 0, 1) if k else np.zeros_like(s)


def small_grid(k, ratio):
    knots = np.array([-1.0, -0.95, 0.2 - k, 0.2, 1.0]) if k else np.array([-1.0, -0.95, 1.0])
    q = lambda a: np.maximum(0.05, 1 + a + k * rho(a, k))
    levels = np.r_[np.geomspace(0.05, 2 + k, 60), ratio]
    s = np.unique(np.r_[knots, np.interp(levels, q(knots)[1:], knots[1:])])
    return s, q(s)


def kernel(w, train, s, lam, k, delta, main):
    wt = w[:, None]
    remove = train[:, None] * rho(s, k) if not main else train[:, None] * bool(k)

    def evaluate(v):
        u = (delta - s + (1 - remove) * v) * lam / wt
        f = wt * np.log1p(u)
        return np.hstack([f, wt * np.log1p(-u)]) if main else f

    base = evaluate(STATES[0])
    ix = np.flatnonzero(~train) if main and k else np.arange(len(w))
    return base.sum(0), ix, [(evaluate(v) - base)[ix] for v in STATES[1:]]


def apply(c, op):
    base, ix, parts = op
    a = c[:, ix]
    return base + sum((a == j).astype(float) @ K for j, K in enumerate(parts, 1))


def chord_min(plus, minus, grid, m, C):
    mid = (grid[1:] + grid[:-1]) * 0.5
    best = np.full((len(C), len(mid)), -np.inf)
    gamma = np.zeros_like(best)
    cost = np.zeros_like(best)
    for g, c in zip(GAMMA, C.T):
        value = c[:, None] + g * m * mid
        mask = value > best
        np.copyto(best, value, where=mask)
        np.copyto(gamma, g, where=mask)
        np.copyto(cost, c[:, None], where=mask)
    p = plus[:, :-1] + np.log(0.8)
    r = minus[:, :-1] + np.log(0.2)
    dp = np.diff(plus, axis=1)
    dr = np.diff(minus, axis=1)
    step = gamma * m * np.diff(grid)
    pi = (dr + step) / (dr - dp)
    safe = np.clip(pi, 1.0e-15, 1 - 1.0e-15)
    t = np.clip((p - r - np.log(safe / (1 - safe))) / (dr - dp), 0, 1)
    t = np.where(pi >= 1, 0.0, np.where(pi <= 0, 1.0, t))
    return np.min(
        np.logaddexp(p + t * dp, r + t * dr) + cost + gamma * m * grid[:-1] + step * t, axis=1
    )


class Product:
    def __init__(self, weights, fold, lam, k, delta):
        self.main = np.flatnonzero(0.95 * weights >= lam * (2 + k))
        self.s = np.unique(
            np.round(np.r_[np.linspace(-1, 1, 81), delta + np.linspace(-0.04, 0.04, 21)], 10)
        )
        self.op = kernel(weights[self.main], fold[self.main] > 0, self.s, lam, k, delta, True)
        h = np.floor(np.log2(1 / weights)).astype(int)
        h[self.main] = -1
        self.small = []
        for key in np.unique(h[h >= 0]):
            ix = np.flatnonzero(h == key)
            w = weights[ix]
            cutoff = 0.95 * w.min() / lam
            s, q = small_grid(k, cutoff)
            local = np.minimum(lam, 0.95 * w.min() / q)
            op = kernel(w, fold[ix] > 0, s, local, k, delta, False)
            loss = w.sum() * (np.diff(q) / q[:-1]) ** 2 / 8
            loss[q[1:] <= cutoff] = 0.0
            err = np.maximum(np.r_[loss, 0], np.r_[0, loss])
            self.small.append((ix, op, err, len(ix) * s[:, None] * GAMMA))

    def __call__(self, c):
        C = np.zeros((len(c), len(GAMMA)))
        for ix, op, err, penalty in self.small:
            v = apply(c[:, ix], op) - err
            for i in range(0, len(v), 64):
                C[i : i + 64] += (v[i : i + 64, :, None] + penalty).min(1)
        pos, neg = np.split(apply(c[:, self.main], self.op), 2, axis=1)
        return chord_min(pos, neg, self.s, len(self.main), C)
