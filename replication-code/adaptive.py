"""Adaptive product rule (Section 4.2 of the paper).

For each pair (prediction, stake lam) fixed before randomisation, rows are split into
  main group : rows whose fractional weight can carry the stake lam at every candidate mean; they share one candidate mean s_0,
               and we average the products with stakes +lam and -lam (weights PLUS and 1-PLUS);
  hub classes: the other certified rows, in dyadic classes of 1/w, each with its own candidate mean s_h, the share rho(s_h) of
               the prediction and the largest stake that keeps its factors positive, at most lam;
  given up   : known exceptional rows and ambiguous rows with small weights (their means are only bounded by -1).
At the true vector of group means the product has expectation at most one.  A candidate t is rejected if the fixed average over
pairs of [minimum over vectors of means compatible with t, and over deletions of b ambiguous rows] exceeds 40.
Every minimum is replaced by a lower bound: chords of concave curves for the main group, a Lagrange multiplier for the classes.
"""

import numpy as np, math, numba as nb

FLOOR = 0.05


@nb.njit(cache=True)
def class_grid(lam, wm, cap, d0, u, base):
    """grid on [-1,1] containing every kink of the stake and of the share of the prediction that is used"""
    ex = [-1.0, -1.0 + FLOOR]
    if cap > 0:
        for v in (d0 - cap, d0):
            ex.append(v)
    # points where the stake switches from its cap u wm/den(s) to lam: den(s)=u wm/lam with den piecewise linear
    y = u * wm / lam
    for s in (y - 1.0, (y - 1.0 - cap + d0) / 2, y - 1.0 - cap):
        ex.append(s)
    g = np.concatenate((base, np.array(ex)))
    g = g[(g >= -1) & (g <= 1)]
    return np.unique(g)


@nb.njit(cache=True)
def class_curve(lam, a, D, G, w, rows, cap, d0, u, base):
    """hub class: at mean s only the share rho(s)=clip(1-(d0-s)/cap,0,1) of the prediction is subtracted, so that scores near
    their upper end count strongly against a mean close to -1.  Returns grid, values, interpolation error bound per cell
    """
    m = len(rows)
    wm = 1e300
    W = 0.0
    for j in range(m):
        i = rows[j]
        W += w[i]
        wm = min(wm, w[i])
    grid = class_grid(lam, wm, cap, d0, u, base)
    Z = len(grid)
    out = np.empty(Z)
    den = np.empty(Z)
    for z in range(Z):
        s = grid[z]
        rho = 0.0 if cap <= 0 else min(1.0, max(0.0, 1 - (d0 - s) / cap))
        den[z] = max(1.0 + s + rho * cap, FLOOR)
        L = min(lam, u * wm / den[z])
        tot = 0.0
        for j in range(m):
            i = rows[j]
            tot += w[i] * math.log(1.0 + L * (a * (D[i] - rho * G[i]) - s) / w[i])
        out[z] = tot
    err = np.empty(Z - 1)
    for z in range(Z - 1):
        h = den[z + 1] - den[z]
        err[z] = W * h * h / (8 * den[z] * den[z])
    return grid, out, err


@nb.njit(cache=True)
def main_curves(R, w, lam, rows, namb, b, sg):
    """log products of the main group for stakes +lam and -lam at the candidate means sg; among the first namb (ambiguous) rows the b
    largest positive terms are removed for each sign separately"""
    m = len(rows)
    Z = len(sg)
    up = np.empty(Z)
    dn = np.empty(Z)
    q = np.empty(max(namb, 1))
    r = np.empty(max(namb, 1))
    for z in range(Z):
        s = sg[z]
        A = 0.0
        B = 0.0
        for j in range(m):
            i = rows[j]
            x = lam * (R[i] - s) / w[i]
            f = w[i] * math.log(1.0 + x)
            h = w[i] * math.log(1.0 - x)
            A += f
            B += h
            if j < namb:
                q[j] = f
                r[j] = h
        if b > 0 and namb > 0:
            o = np.partition(q[:namb], namb - b)
            t = np.partition(r[:namb], namb - b)
            for j in range(namb - b, namb):
                A -= max(o[j], 0.0)
                B -= max(t[j], 0.0)
        up[z] = A
        dn[z] = B
    return up, dn


OFF = np.array([0.0, 1.5, 3.5, 6.0, 9.0, 13.0, 19.0, 28.0, 42.0, 65.0, 100.0])
PLUS = 0.8  # share of the product with stake +lam in the main group


@nb.njit(cache=True)
def main_grid(R, rows, namb, b, lam, off):
    """cell ends for the mean of the main group: fine between and around its two trimmed means"""
    m = len(rows)
    S = 0.0
    for j in range(m):
        S += R[rows[j]]
    lo = hi = S
    if b > 0 and namb > 0:
        o = np.sort(R[rows[:namb]])
        for j in range(b):
            lo -= o[namb - 1 - j]
            hi -= o[j]
    k = m - b
    lo /= k
    hi /= k
    g = np.concatenate(
        (np.array([-1.0, 1.0]), lo - off / (lam * k), hi + off / (lam * k), np.linspace(lo, hi, 6))
    )
    g = np.minimum(1.0, np.maximum(-1.0, g))
    return np.unique(g)


@nb.njit(cache=True)
def hub_dual(Cstart, cg, cv, ce, cn, mu):
    """G(mu)=sum over classes of min_s F_h(s)+mu n_h s; between grid points a curve lies above its chord less the stored error"""
    out = np.zeros(len(mu))
    for k in range(len(mu)):
        for c in range(len(Cstart) - 1):
            be = mu[k] * (Cstart[c + 1] - Cstart[c])
            best = 1e300
            for z in range(cn[c] - 1):
                v = min(cv[c, z] + be * cg[c, z], cv[c, z + 1] + be * cg[c, z + 1]) - ce[c, z]
                if v < best:
                    best = v
            out[k] += best
    return out


MU = np.concatenate((np.zeros(1), np.geomspace(1e-5, 0.5, 90)))


@nb.njit(cache=True)
def cell_min(a0, a1, b0, b1, w, plus):
    """minimum over 0<=x<=w of log{plus exp(a0+a1 x)+(1-plus) exp(b0+b1 x)}, a convex function"""
    x = 0.0
    if a1 >= 0.0 and b1 >= 0.0:
        x = 0.0
    elif a1 <= 0.0 and b1 <= 0.0:
        x = w
    else:
        la = math.log(plus * abs(a1))
        lb = math.log((1.0 - plus) * abs(b1))
        x = (lb + b0 - la - a0) / (a1 - b1)
        x = min(w, max(0.0, x))
    A = a0 + a1 * x
    B = b0 + b1 * x
    M = max(A, B)
    return M + math.log(plus * math.exp(A - M) + (1.0 - plus) * math.exp(B - M))


@nb.njit(cache=True)
def pair_stat(T, sg, up, dn, m, lost, b, nH, G, mu, n, plus):
    """certified lower bound of the log product minimised over the means compatible with a mean of at most T.  In each cell the two
    concave curves of the main group are replaced by their chords; for every multiplier mu the minimum over the cell is exact, and
    the best multiplier is found by a search on a concave function"""
    if m <= 0:
        return -1e300
    tot = 1e300
    top = (n * T + lost + b + nH) / m  # the main group's mean cannot exceed this
    for z in range(len(sg) - 1):
        if sg[z] > top:
            break
        w = min(sg[z + 1], top) - sg[z]
        h = sg[z + 1] - sg[z]
        a1 = (up[z + 1] - up[z]) / h
        b1 = (dn[z + 1] - dn[z]) / h
        y = n * T + lost + b - m * sg[z]
        if nH == 0.0:
            v = cell_min(up[z], a1, dn[z], b1, w, plus)
        else:
            lo = 0
            hi = len(mu) - 1
            v = -1e300
            while hi - lo > 3:
                k1 = lo + (hi - lo) // 3
                k2 = hi - (hi - lo) // 3
                f1 = (
                    G[k1]
                    - mu[k1] * y
                    + cell_min(up[z], a1 + mu[k1] * m, dn[z], b1 + mu[k1] * m, w, plus)
                )
                f2 = (
                    G[k2]
                    - mu[k2] * y
                    + cell_min(up[z], a1 + mu[k2] * m, dn[z], b1 + mu[k2] * m, w, plus)
                )
                v = max(v, f1, f2)
                if f1 < f2:
                    lo = k1
                else:
                    hi = k2
            for k in range(lo, hi + 1):
                v = max(
                    v,
                    G[k]
                    - mu[k] * y
                    + cell_min(up[z], a1 + mu[k] * m, dn[z], b1 + mu[k] * m, w, plus),
                )
        if v < tot:
            tot = v
        if tot < -1e3:
            break
    return tot


BASE = np.unique(
    np.concatenate([-1 + 0.05 * np.geomspace(1, 40, 14), np.linspace(-0.6, 1, 11)])
)  # finer near -1


class Plan:
    """fixed before randomisation"""

    def __init__(self, w, state, b, lams, caps, u=0.95, d0=0.2):
        self.n = n = len(w)
        self.w = w
        self.b = int(b)
        self.u = u
        self.d0 = d0
        self.pairs = []
        lev = np.floor(np.log2(1 / w) + 1e-9).astype(int)
        for p, cap in enumerate(caps):
            for lam in lams:
                ok = w * u >= lam * (2 + cap)
                amb = np.flatnonzero((state == 1) & ok)
                cer = np.flatnonzero((state == 0) & ok)
                lost = int((state == 2).sum() + ((state == 1) & ~ok).sum())
                bb = self.b
                if len(amb) <= bb:
                    lost += len(amb)
                    amb = amb[:0]
                    bb = 0
                C = [
                    np.flatnonzero((state == 0) & ~ok & (lev == l))
                    for l in np.unique(lev[(state == 0) & ~ok])
                ]
                st = np.concatenate([[0], np.cumsum([len(c) for c in C])]).astype(np.int64)
                Cr = np.concatenate(C) if C else np.zeros(0, np.int64)
                self.pairs.append(
                    (
                        p,
                        float(lam),
                        float(cap),
                        np.concatenate([amb, cer]).astype(np.int64),
                        len(amb),
                        bb,
                        lost,
                        Cr.astype(np.int64),
                        st,
                    )
                )


class Stat:
    """curves for one direction a and one data set; call with a candidate"""

    def __init__(self, pl, a, D, Gs, prior):
        self.pl = pl
        K = len(pl.pairs) // len(Gs)
        self.lp = np.log(np.repeat(prior, K) / K)
        N = len(BASE) + 9
        self.cur = []
        for p, lam, cap, U, na, bb, lost, Cr, st in pl.pairs:
            m = len(U) - bb
            if m <= 0:
                self.cur.append(None)
                continue
            R = a * (D - Gs[p])
            sg = main_grid(R, U, na, bb, lam, OFF)
            up, dn = main_curves(R, pl.w, lam, U, na, bb, sg)
            q = len(st) - 1
            g = np.zeros((q, N))
            v = np.zeros((q, N))
            e = np.zeros((q, N))
            c = np.zeros(q, np.int64)
            for j in range(q):
                x, y, z = class_curve(
                    lam, a, D, Gs[p], pl.w, Cr[st[j] : st[j + 1]], cap, pl.d0, pl.u, BASE
                )
                k = len(x)
                c[j] = k
                g[j, :k] = x
                v[j, :k] = y
                e[j, : k - 1] = z
            self.cur.append(
                (
                    sg,
                    up,
                    dn,
                    m,
                    float(lost),
                    bb,
                    float(len(Cr)),
                    hub_dual(st, g, v, e, c, MU) if q else np.zeros(len(MU)),
                )
            )

    def parts(self, T):
        return np.array(
            [-1e300 if c is None else pair_stat(T, *c, MU, self.pl.n, PLUS) for c in self.cur]
        )

    def __call__(self, T):
        v = self.parts(T) + self.lp
        m = v.max()
        return m if m >= 1e200 or m < -1e200 else m + math.log(np.exp(v - m).sum())

    def limit(self, thr=3.68888, it=24):
        lo, hi = -1.0, 1.0
        if self(-1.0 + 1e-9) <= thr:
            return -1.0
        for _ in range(it):
            mid = 0.5 * (lo + hi)
            if self(mid) > thr:
                lo = mid
            else:
                hi = mid
        return lo


def interval(pl, D, Gs, prior, thr=3.68888):
    return Stat(pl, 1.0, D, Gs, prior).limit(thr), -Stat(pl, -1.0, D, Gs, prior).limit(thr)
