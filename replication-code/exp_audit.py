"""Section S7: audit extension of the count rule (12) and of the score-weighted rule (13).
n=1024 rows with private sources, a audited rows, no shared failures.  Usage: python exp_audit.py"""

import numpy as np, math, csv
from scipy.stats import hypergeom, binom, norm

n = 1024


def pmf_flags(u, a, s, f):
    """law of T_u"""
    h = np.arange(max(0, a - (n - u)), min(u, a) + 1)
    w = hypergeom.pmf(h, n, u, a)
    out = np.zeros(a + 1)
    for hh, ww in zip(h, w):
        if ww < 1e-15:
            continue
        out += ww * np.convolve(
            binom.pmf(np.arange(hh + 1), hh, s), binom.pmf(np.arange(a - hh + 1), a - hh, f)
        )
    return out


def upper_counts(a, s, f):
    """U(t) for every flag count t, using monotonicity in u"""
    U = np.zeros(a + 1, int)
    lo = np.zeros(a + 1, int)
    hi = np.full(a + 1, n)
    cache = {}

    def cdf(u):
        if u not in cache:
            cache[u] = np.cumsum(pmf_flags(u, a, s, f))
        return cache[u]

    for t in range(a + 1):
        l, h = (U[t - 1] if t else 0), n
        if cdf(n)[t] > 0.01:
            U[t] = n
            continue
        if cdf(l)[t] <= 0.01:
            U[t] = 0 if l == 0 else l
            continue
        while h - l > 1:
            m = (l + h) // 2
            if cdf(m)[t] > 0.01:
                l = m
            else:
                h = m
        U[t] = l
    return U


def weighted(D, S, F, a, s, f, g, eps=0.005):
    """hat theta for both signs; the tilt is chosen from (scores, a, f, g) only"""
    L = math.log(1 / eps)
    d = s - f
    v = f * (1 - f)
    out = []
    for sg in (1, -1):
        psi = (1 + sg * D) / 2
        q = (psi**2).mean()
        lams = np.geomspace(1e-3, 8, 160)
        best = (9, None)
        pb = psi.mean()
        for lam in lams:  # planning value: flags at rate f+g on clean rows
            A = np.mean(np.exp(lam * f * psi) * (1 - f + f * np.exp(-lam * psi)))
            val = (A - math.exp(-(lam * a * g * pb + L) / a)) / (d * (1 - math.exp(-lam)))
            if val < best[0]:
                best = (val, lam, A)
        lam, A = best[1], best[2]
        out.append(
            min(
                pb,
                max(
                    0.0,
                    (A - math.exp(-(lam * ((F - f) * psi[S]).sum() + L) / a))
                    / (d * (1 - math.exp(-lam))),
                ),
            )
        )
    return out


if __name__ == "__main__":
    R = 2048
    rows = []
    for a in (512, 1024):
        for s, f, g in (
            (1.0, 0.0, 0.0),
            (0.8, 0.0, 0.0),
            (0.8, 0.05, 0.0),
            (0.8, 0.0, 0.05),
            (0.8, 0.05, 0.05),
            (0.8, 0.2, 0.0),
        ):
            U = upper_counts(a, s, f)
            for name, b in (("clean", 0), ("32 exceptions", 32)):
                rng = np.random.default_rng(
                    [8601, a, int(1000 * s), int(1000 * f), int(1000 * g), b]
                )
                c = np.zeros(R)
                w = np.zeros(R)
                mc = np.zeros(R)
                mw = np.zeros(R)
                exc = np.zeros(n, bool)
                exc[:b] = True
                for r in range(R):
                    X = rng.choice([-1.0, 1.0], n)
                    D = 0.38 * X
                    D[exc] = 0.7 * rng.choice([-1.0, 1.0])
                    S = rng.permutation(n)[:a]
                    F = rng.random(a) < np.where(exc[S], s, f + g)
                    c[r] = min(U[F.sum()], n)
                    tp, tm = weighted(D, S, F, a, s, f, g)
                    w[r] = 2 * tp + 2 * tm
                    mc[r] = c[r] < b
                    mw[r] = (tp < ((1 + D[exc]) / 2).sum() / n) or (
                        tm < ((1 - D[exc]) / 2).sum() / n
                    )
                rows.append(
                    [
                        a,
                        s,
                        f,
                        g,
                        name,
                        np.minimum(4 * c / n, 2).mean(),
                        w.mean(),
                        100 * mc.mean(),
                        100 * mw.mean(),
                    ]
                )
                print(*[round(x, 4) if isinstance(x, float) else x for x in rows[-1]], flush=True)
    with open("out/audit.csv", "w", newline="") as fh:
        q = csv.writer(fh)
        q.writerow(
            [
                "a",
                "s0",
                "f",
                "g",
                "schedule",
                "ext_count",
                "ext_weighted",
                "miss_count",
                "miss_weighted",
            ]
        )
        q.writerows(rows)
