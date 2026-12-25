"""Compares shifts.shifted with adaptive.Stat on random assignments, for candidates and confidence limits.  Usage: python check_shifts.py"""

import time
from common import *
from shifts import shifted

rng = np.random.default_rng(8901)
for info, b, order in (
    ("full", 0, HO),
    ("mask", 256, HO),
    ("mask", 640, HO),
    ("id", 640, HO),
    ("mask", 256, uniform_order(3)),
):
    I = Info(info, b, order=order)
    worst = times = np.zeros(2)
    for _ in range(4):
        X, W = draw(rng)
        base = 0.05 * X + 0.70 * peer(P0, X, W)
        G = I.learned(X, W, base)
        t0 = time.time()
        both = shifted(I.plan, SH, base, G, PRIOR)
        fast = [[(s(0.0), s(-0.2), s.limit()) for s in pair] for pair in both]
        t1 = time.time()
        slow = [[(s(0.0), s(-0.2), s.limit()) for s in I.adaptive(X, W, d + base, G)] for d in SH]
        t2 = time.time()
        gap = np.abs(np.array(fast) - np.array(slow))
        worst = np.maximum(worst, (gap[..., :2].max(), gap[..., 2].max()))
        times = times + (t1 - t0, t2 - t1)
    print(
        info,
        b,
        "largest difference of a statistic %.1e, of a limit %.1e; time %.1f s and %.1f s"
        % (*worst, *times),
        flush=True,
    )
