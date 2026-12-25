"""The adaptive statistic for the scores base + d at several common shifts d, in both directions.
In the main group a score and a candidate mean enter the log products only through their difference, and the two directions
exchange the stakes +lambda and -lambda.  The curves of the main group are therefore computed once, on the union of the grids
of all shifts.  Everything else is as in adaptive.Stat; check_shifts.py compares the two."""

from adaptive import *


def class_dual(pl, lam, cap, a, D, G, Cr, st):
    """the part of the lower bound that comes from the classes of rows with small weights"""
    q, N = len(st) - 1, len(BASE) + 9
    if q == 0:
        return np.zeros(len(MU))
    x, v, e, k = np.zeros((q, N)), np.zeros((q, N)), np.zeros((q, N)), np.zeros(q, np.int64)
    for j in range(q):
        rows = Cr[st[j] : st[j + 1]]
        grid, val, err = class_curve(lam, a, D, G, pl.w, rows, cap, pl.d0, pl.u, BASE)
        k[j] = len(grid)
        x[j, : k[j]], v[j, : k[j]], e[j, : k[j] - 1] = grid, val, err
    return hub_dual(st, x, v, e, k, MU)


def shifted(pl, shifts, base, Gs, prior):
    """for every shift the pair of statistics for directions +1 and -1, each an object of class Stat"""
    out = []
    for d in shifts:
        pair = (Stat.__new__(Stat), Stat.__new__(Stat))
        for s in pair:
            K = len(pl.pairs) // len(Gs)
            s.pl, s.lp, s.cur = pl, np.log(np.repeat(prior, K) / K), []
        out.append(pair)
    for p, lam, cap, U, na, bb, lost, Cr, st in pl.pairs:
        m = len(U) - bb
        if m <= 0:
            for pair in out:
                for s in pair:
                    s.cur.append(None)
            continue
        R = base - Gs[p]
        grids = [main_grid(R + d, U, na, bb, lam, OFF) for d in shifts]
        x = np.concatenate([g - d for g, d in zip(grids, shifts)])
        _, first, at = np.unique(np.round(x, 11), return_index=True, return_inverse=True)
        up, dn = main_curves(R, pl.w, lam, U, na, bb, x[first])
        pos = 0
        for g, d, (plus, minus) in zip(grids, shifts, out):
            i = at[pos : pos + len(g)]
            pos += len(g)
            rest = (m, float(lost), bb, float(len(Cr)))
            dual = [class_dual(pl, lam, cap, a, base + d, Gs[p], Cr, st) for a in (1.0, -1.0)]
            plus.cur.append((g, up[i], dn[i], *rest, dual[0]))
            minus.cur.append((-g[::-1], dn[i[::-1]], up[i[::-1]], *rest, dual[1]))
    return out
