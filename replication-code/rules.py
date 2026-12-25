"""Folds and fitted predictions of the adaptive rule, the range rules (Optimal, Count, Trim) and the two comparators with a fixed
prediction (Reference, Visible).  Every rule sees scores D in [-1,1] and the visible input lists.  All tests use .025 per direction.
"""

import numpy as np, math

LOG40 = 3.68888


def folds(lab, total=None, shares=(0.02, 0.08, 0.3), seed=11, rule="reach"):
    """Ordered folds of whole blocks; returns the fold of each row.  lab numbers the blocks by their smallest row, and
    numpy.random.default_rng(seed).permutation puts them in order.
    "reach" (the rule of the paper): a block joins fold f while the rows placed before it have reached exactly f of the
    shares, so every cut is the first block boundary at or above its target.  Shares refer to total, by default len(lab).
    "nearest" (for comparison only): every cut is the block boundary closest to its target."""
    size = np.bincount(lab)
    order = np.random.default_rng(seed).permutation(len(size))
    ends = np.cumsum(size[order]) / (total or len(lab))
    fold = np.empty(len(size), int)
    if rule == "reach":
        fold[order] = np.searchsorted(shares, np.concatenate([[0], ends[:-1]]), side="right")
    elif rule == "nearest":
        cuts = [np.argmin(np.abs(ends - v)) + 1 for v in shares]
        fold[order] = np.searchsorted(cuts, np.arange(len(size)), side="right")
    else:
        raise ValueError(rule)
    return fold[lab]


def crossfit(D, F, feats, certified, cap=0.8):
    """sequential least squares: fold f uses only certified rows of earlier folds.  Slopes only; the level is never subtracted."""
    n = len(D)
    g = np.zeros(n)
    M = np.ones(n)
    Z = np.column_stack([np.ones(n)] + feats)
    for f in range(1, F.max() + 1):
        tr = certified & (F < f)
        ev = F == f
        if tr.sum() < 4 * Z.shape[1]:
            continue
        th = np.linalg.lstsq(Z[tr], D[tr], rcond=None)[0][1:]
        s = np.abs(th).sum()
        th = th * min(1.0, cap / max(s, 1e-12))
        g[ev] = Z[ev, 1:] @ th
        M[ev] = 1 + min(s, cap)
    return g, M


# ---- Range, Count, Trim ----
def range_reject(D, w, b, H, which):
    n = len(D)
    q = 1 / w
    c = np.sort(q)[:b].sum() if which == "trim" else 0.0
    R = lambda Q: math.sqrt(2 * LOG40 * Q)
    if which == "count":
        rad = (R(q.sum()) + 2 * b) / n
        m = D.mean()
        return m - rad, m + rad
    s = np.sort(D[H])
    S = D.sum()
    Q = q.sum() - b
    return (S - s[len(s) - b :].sum() - R(Q) - b) / n, (S - s[:b].sum() + R(Q) + b) / n


# ---- Reference and Visible with a fixed prediction (S8.3) ----
LAMR = np.unique(
    np.concatenate([np.arange(0, 10.01, 0.25), np.arange(10, 250.1, 1), np.arange(250, 800.1, 10)])
)


def make_L(w, A, coef, logp):
    """returns t -> L_A(t) for the prediction coef=(own,peer); eight equally likely input states"""
    vals = np.sort(
        np.repeat([coef[0] + coef[1], coef[1] - coef[0], coef[0] - coef[1], -coef[0] - coef[1]], 2)
    )[::-1]
    wa = np.sort(w[A])
    m = len(wa)
    cs = np.concatenate([[0], np.cumsum(wa)])
    lk = -np.log(1 - np.arange(8) / 8)

    def L(t):
        if m == 0:
            return 0.0
        if t < -0.25:
            return -float(m)
        h = np.concatenate([[0], np.cumsum((1 + t + vals) / 8)])[:8]
        dh = np.diff(h)
        dl = np.diff(lk)
        # increments decrease, so the inner maximum is the sum of positive parts
        pen = LAMR * logp
        for a, l in zip(dh, dl):
            k = np.searchsorted(wa, a / np.maximum(LAMR * l, 1e-300))
            pen = pen + k * a - LAMR * l * cs[k]
        return m * t - pen.min() - 1e-6

    return L
