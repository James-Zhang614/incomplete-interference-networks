"""Table S1: limiting lower bounds l(x) and r(x) for private sources and b = x sqrt(n) exceptional rows (Theorem 4(iii)).

For step functions on a grid the constraint sup_Q int nu dQ <= .05 over couplings of U ~ N(0,v) and W in [-a0, 2x-a0], E W = 0,
is dual to the existence of gamma and q with nu(u+w) <= q(u) + gamma w and int q dN(0,v) <= .05.  This gives linear programmes.
Usage: python limits_lp.py            (six minutes; HiGHS through scipy)"""

import math, time
import numpy as np, scipy.sparse as sp
from scipy import integrate
from scipy.optimize import linprog
from scipy.stats import norm

Phi, z = norm.cdf, norm.ppf


def programme(x, h, variances, half, kind, r=None):
    """grid step h on [-half, half]; kind 'length' minimises int(1-nu), kind 'test' maximises the guaranteed power at separation r"""
    W = int(round(2 * x / h))
    nT = int(round(half / h))
    N = 2 * nT + 1
    ix = lambda k: np.clip(k, -nT, nT) + nT
    I, J, V, b = [], [], [], []
    row = 0
    nv = N + (kind == "test")
    lb = [0] * nv
    ub = [1] * nv
    rk = 0 if r is None else int(round(r / h))
    for vv in variances:
        sd = math.sqrt(vv)
        if vv == 0:
            U = np.array([0])
            pu = np.array([1.0])
        else:
            m = int(math.ceil(4.3 * sd / h))
            U = np.arange(-m, m + 1)
            e = (U + 0.5) * h / sd
            pu = np.diff(np.concatenate([[0], Phi(e[:-1]), [1]]))
        nu = len(U)
        for a in range(W + 1):  # position of the interval that contains W
            w = np.arange(-a, W - a + 1)
            uu, ww = np.repeat(np.arange(nu), len(w)), np.tile(w, nu)
            q = len(uu)
            for side in range(1 + (kind == "test")):  # size constraint, then power constraint
                lam = nv
                s0 = nv + 1
                nv += 1 + nu
                lb += [None] * (1 + nu)
                ub += [None] * (1 + nu)
                rr = row + np.arange(q)
                row += q
                sg = 1.0 if side == 0 else -1.0
                I += [rr] * 3
                J += [ix(U[uu] + ww + (rk if side else 0)), np.full(q, lam), s0 + uu]
                V += [sg * np.ones(q), -ww * h, -sg * np.ones(q)]
                b += [0.0] * q
                if side == 0:
                    I.append(np.full(nu, row))
                    J.append(s0 + np.arange(nu))
                    V.append(pu)
                    b.append(0.05)
                else:
                    I.append(np.full(nu + 1, row))
                    J.append(np.r_[N, s0 + np.arange(nu)])
                    V.append(np.r_[1.0, -pu])
                    b.append(0.0)
                row += 1
    A = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(row, nv))
    c = np.zeros(nv)
    if kind == "length":
        c[:N] = -h
    else:
        c[N] = -1
    k = np.arange(1, nT + 1)
    E = sp.csr_matrix(
        (np.r_[np.ones(nT), -np.ones(nT)], (np.r_[k - 1, k - 1], np.r_[nT + k, nT - k])),
        shape=(nT, nv),
    )  # even functions
    s = linprog(
        c,
        A_ub=A,
        b_ub=np.array(b),
        A_eq=E,
        b_eq=np.zeros(nT),
        bounds=list(zip(lb, ub)),
        method="highs",
    )
    assert s.status == 0, s.message
    return N * h + s.fun if kind == "length" else -s.fun


def ell(x, h, vs=(1.0, 0.25, 0.0)):
    return programme(x, h, vs, 2 * x + 6, "length")


def rsep(x, h, vs=(1.0, 0.25, 0.0)):
    """smallest separation with guaranteed power .8, by bisection on the grid and linear interpolation"""
    lo, hi = int((2.4 + 1.6 * x) / h), int((3 + 4 * x) / h) + 2
    f = {}
    g = lambda i: f.setdefault(i, programme(x, h, vs, i * h + 2 * x + 5, "test", i * h))
    while hi - lo > 1:
        m = (lo + hi) // 2
        lo, hi = (lo, m) if g(m) >= 0.8 else (m, hi)
    return lo * h + (0.8 - g(lo)) / (g(hi) - g(lo)) * h


def upper(q, x):
    a = z(1 - q)
    return a + 2 * x * (1 - q) + integrate.quad(lambda s: Phi(-a - s), 0, 2 * x)[0]


if __name__ == "__main__":
    t = time.time()
    print("x  l(x)  2u  ratio  r(x)  u+u  ratio")
    for x, h1, h2 in (
        (0.25, 0.025, 0.05),
        (0.5, 0.05, 0.05),
        (1, 0.1, 0.1),
        (2, 0.125, 0.2),
        (3, 0.15, 0.25),
    ):
        a, c = ell(x, h1), rsep(x, h2)
        A, C = 2 * upper(0.025, x), upper(0.025, x) + upper(0.2, x)
        print(
            x,
            f"{a:.3f} {A:.3f} {A / a:.3f}   {c:.3f} {C:.3f} {C / c:.3f}   {time.time() - t:.0f}s",
            flush=True,
        )
