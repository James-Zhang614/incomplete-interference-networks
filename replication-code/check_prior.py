"""Numerical checks for S1.1 and the paragraph on the recorded nominations in S1.5.

1. For five small incidences we draw 4,000 schedules from the prior at level 2.2 and compute the target exactly, by enumerating
   the assignments of each list.  The argument needs Pr(target >= 0.71 sqrt V) > 0.744.
2. For the recorded nominations we evaluate the lower bound for separation from (9) with the actual p_i and d_i.
Usage: python check_prior.py          (part 2 needs data/facebook_edges.txt)"""

import itertools
import os

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from constants import moments


def optimum(lists, c, sweeps=200000):
    """row weights minimising sum c_i^2/w_i under unit load at every source, by the multiplicative iteration of S8.1"""
    m = max(j for l in lists for j in l) + 1
    A = np.zeros((len(lists), m))
    for i, l in enumerate(lists):
        A[i, l] = 1
    nu = np.ones(m) / m
    for k in range(sweeps):
        w = c / np.sqrt(A @ nu)
        load = A.T @ w
        nu = nu * load**2
        w = w / np.maximum(1, (A * load).max(1))
        upper, lower = (c**2 / w).sum(), (c * np.sqrt(A @ nu)).sum() ** 2 / nu.sum()
        if upper / lower - 1 < 1e-10:
            break
    return A, w, upper, np.sqrt(nu / nu.sum())


def target(A, c, V, y, beta, clip, eps):
    """average effect of schedule (8) for each row of eps, exact over the assignments of each list"""
    out = np.zeros(len(eps))
    for a, ci in zip(A, c):
        N = np.flatnonzero(a)
        d = np.linalg.norm(y[N])
        S = np.array(list(itertools.product([-1, 1], repeat=len(N)))).T
        out += ci * np.clip((beta * d + (eps[:, N] * y[N] / d) @ S) / clip, -1, 1).mean(1)
    return out


def separation(p, d):
    """largest r/sqrt V certified by Cantelli's inequality in (9) over beta and the clipping point"""

    def value(x):
        beta, clip = x
        need = (norm.cdf(beta - norm.ppf(0.975)) + norm.cdf(-beta - norm.ppf(0.975))) / 0.8
        if not (0.05 < need < 0.9999 and clip > 0.001):
            return 0.0
        m, v = moments(d, beta, clip)
        return -((p * m / d).sum() - np.sqrt(need / (1 - need) * (p * v).sum()))

    return -min(
        minimize(value, (b, k), method="Nelder-Mead").fun
        for b in (1.8, 2.2, 2.6)
        for k in (0.05, 0.3, 0.7)
    )


if __name__ == "__main__":
    rng = np.random.default_rng(8801)
    eq = lambda k: np.ones(k) / k
    designs = {
        "one common source": ([[0]] * 10, eq(10)),
        "30 private rows": ([[i] for i in range(30)], eq(30)),
        "ring of 24 rows": ([[i, (i + 1) % 24] for i in range(24)], eq(24)),
        "12 rows sharing a hub": ([[i, 12] for i in range(12)], eq(12)),
        "unequal design": (
            [[0, 1, 2], [0], [1, 3], [3, 4], [2, 4]],
            np.array([0.4, 0.05, 0.25, 0.2, 0.1]),
        ),
    }
    for name, (lists, c) in designs.items():
        A, w, V, y = optimum(lists, c)
        t = target(A, c, V, y, 2.2, 0.7, rng.standard_normal((4000, A.shape[1])))
        null = target(A, c, V, y, 0.0, 0.7, rng.standard_normal((50, A.shape[1])))
        print(
            f"{name:24s} V {V:.5f}  Pr(target >= .71 sqrt V) {np.mean(t >= 0.71 * np.sqrt(V)):.4f}  largest null target {np.abs(null).max():.1e}"
        )
    if os.path.exists("data/facebook_edges.txt"):
        from design import hub_order, incidence, n, nominations, optimal_weights

        P = nominations()
        hidden = P.copy()
        hidden[hub_order(P)[:640]] = -1
        for name, q in (("complete nominations", P), ("visible lists, 640 hidden", hidden)):
            w = optimal_weights(incidence(q)[0])[0]
            V = (1 / w).sum() / n**2
            d = 1 / (n * w * np.sqrt(V))
            p = w * d**2
            print(
                f"{name:28s} sqrt V {np.sqrt(V):.5f}  sum p {p.sum():.4f}  sum p d {(p * d).sum():.3f}  separation {separation(p, d):.3f} sqrt V"
            )
