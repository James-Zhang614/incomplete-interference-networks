"""Shared pieces of the friendship experiments: assignment draws, plans for each kind of network information, rules."""

import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import math, numpy as np, scipy.sparse as sp
from design import *
from rules import *
from adaptive import *

P0 = nominations()
HO = hub_order(P0)
CAPS = (0.0, 0.8)
PRIOR = np.array([0.2, 0.8])
SH = np.arange(11) / 40


def stakes(w, keepmass=0.5, ratio=3.0, cap=0.8, u=0.95):
    """range-optimal stake and its multiples by 3 while at least half of the rows can carry them"""
    out = [math.sqrt(2 * LOG40 / (1 / w).sum())]
    while np.mean(w * u >= out[-1] * ratio * (2 + cap)) >= keepmass:
        out.append(out[-1] * ratio)
    return np.array(out)


def draw(rng, k=None):
    return rng.choice([-1.0, 1.0], n), rng.choice([-1.0, 1.0], n)


def peer(p, X, W):
    return np.where(p >= 0, X[np.maximum(p, 0)], W)


def uniform_order(g):
    """order in which nominations are hidden uniformly at random; each group of assignments has its own"""
    act = np.flatnonzero(P0 >= 0)
    return act[np.random.default_rng([2026, g]).permutation(len(act))]


class Info:
    """network information available to the analyst: 'full', 'mask' (b hidden nominations, identities unknown) or 'id' (identities known)"""

    def __init__(self, info, b=0, order=HO, fixed=(0.05, 0.70), seed=11, split="reach"):
        p = P0.copy()
        hid = order[:b]
        if info != "full":
            p[hid] = -1
        st = np.zeros(n, np.int64)
        if info == "mask":
            st[p < 0] = 1
        if info == "id":
            st[hid] = 2
        keep = st != 2
        A, r = incidence(p, keep)
        w_, self.Q, self.Qlo, _ = optimal_weights(A)
        w = np.ones(n)
        w[r] = w_
        lab = np.zeros(n, int)
        lab[r] = blocks(A)
        self.block = np.where(keep, 0, -1)
        self.block[r] = lab[r]
        F = np.zeros(n, int)
        F[r] = folds(lab[r], n, seed=seed, rule=split)  # shares of all n rows
        self.kind, self.p, self.st, self.w, self.F, self.b, self.keep = (
            info,
            p,
            st,
            w,
            F,
            (b if info == "mask" else 0),
            keep,
        )
        self.lost = int((~keep).sum())
        self.H = st == 1
        self.cert = (p >= 0) if info == "mask" else keep
        self.lam = stakes(w[keep])
        self.plan = Plan(w, st, self.b, self.lam, CAPS)
        self.fixed = fixed
        self.L = make_L(
            w, self.cert if info == "mask" else keep, fixed, 4.382027 if info == "mask" else LOG40
        )

    def learned(self, X, W, D):
        g, _ = crossfit(D, self.F, [X, peer(self.p, X, W)], self.cert)
        return np.vstack([np.zeros(n), g])

    def adaptive(self, X, W, D, G=None):
        G = self.learned(X, W, D) if G is None else G
        return Stat(self.plan, 1.0, D, G, PRIOR), Stat(self.plan, -1.0, D, G, PRIOR)

    def fixed_limits(self, X, W, D):
        """Reference (certified rows only) or Visible (ambiguous rows through nonnegative losses), S8.3"""
        g = self.fixed[0] * X + self.fixed[1] * peer(self.p, X, W)
        out = []
        c = self.cert if self.kind == "mask" else self.keep
        for a in (1.0, -1.0):
            v = self.L(min(0.25, (a * (D - g))[c].min()))
            if self.kind == "mask":
                h0 = self.H.sum() - self.b
                l = np.maximum(0, 0.25 + a * (g - D))[self.H].sum()
                U = (0.25 * l + 2 * 4.382027) / (1 - math.exp(-0.25))
                v += max(-h0, 0.25 * h0 - U) - self.b
            out.append((v - self.lost) / n)
        return out[0], -out[1]

    def range_limits(self, D):
        if self.kind == "mask":
            return range_reject(D, self.w, self.b, self.H, "trim")
        R = math.sqrt(2 * LOG40 * (1 / self.w[self.keep]).sum())
        S = D[self.keep].sum()
        return (S - R - self.lost) / n, (S + R + self.lost) / n


def excl0(l):
    return l[0] > 0 or l[1] < 0
