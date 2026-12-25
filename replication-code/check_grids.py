"""How far the grids of Section S8.4 matter: power of the adaptive rule at |delta| = 0.15 with complete nominations on the assignments of
Table 2 when the two grids of means have six times and the grid of multipliers four times as many points.  A refined grid contains the original one, so the lower bound can only rise and the rule stays valid.
Writes out/grids.csv with one row per group.  Usage: python check_grids.py"""

import csv, time
import adaptive
from common import *
from multiprocessing import Pool

GROUPS, REP, SHIFT = 64, 256, 0.15
I = Info("full")


def dense(x, k):
    """k-1 equally spaced points inside every cell of the grid x"""
    return np.unique(
        np.concatenate([x[:-1] + (x[1:] - x[:-1]) * j / k for j in range(k)] + [x[-1:]])
    )


GRIDS = {
    "paper": (adaptive.OFF, adaptive.BASE, adaptive.MU),
    "refined": (
        dense(adaptive.OFF, 6),
        dense(adaptive.BASE, 6),
        np.concatenate([[0.0], np.geomspace(1e-5, 0.5, 357)]),
    ),
}


def run(g):
    rng = np.random.default_rng([8101, g])
    hit = np.zeros(len(GRIDS))
    for _ in range(REP):
        X, W = draw(rng)
        D = SHIFT + 0.05 * X + 0.70 * peer(P0, X, W)
        G = I.learned(X, W, D)
        for k, (adaptive.OFF, adaptive.BASE, adaptive.MU) in enumerate(GRIDS.values()):
            hit[k] += any(s(0.0) > LOG40 for s in I.adaptive(X, W, D, G))
    return hit / REP


if __name__ == "__main__":
    t = time.time()
    with Pool(4) as P, open("out/grids.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", *GRIDS])
        for g, p in enumerate(P.imap(run, range(GROUPS))):
            w.writerow([g, *p])
    print(f"{time.time()-t:.0f}s")
