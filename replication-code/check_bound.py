"""Checks the certified lower bound of the adaptive rule against direct evaluation of the product (10).
For random data, candidates T and pairs we search over feasible group means and exceptional sets for the smallest log product.
It must never fall below the bound.  Usage: python check_bound.py [seed]"""

import sys

from exp_robust import *

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 4


def direct(pl, pair, a, D, G, s0, sh, B):
    """log product (10), written out from the definition"""
    p, lam, cap, U, na, bb, lost, Cr, st = pair
    w = pl.w
    R = a * (D - G[p])
    keep = np.setdiff1d(U, B) if len(B) else U
    x = lam * (R[keep] - s0) / w[keep]
    P = (w[keep] * np.log1p(x)).sum()
    M = (w[keep] * np.log1p(-x)).sum()
    k = max(P, M)
    tot = k + math.log(0.8 * math.exp(P - k) + 0.2 * math.exp(M - k))
    worst = min((1 + x).min(), (1 - x).min())
    for j in range(len(st) - 1):
        r = Cr[st[j] : st[j + 1]]
        s = sh[j]
        rho = 0.0 if cap <= 0 else min(1.0, max(0.0, 1 - (pl.d0 - s) / cap))
        q = max(1 + s + rho * cap, 0.05)
        L = min(lam, 0.95 * w[r].min() / q)
        f = 1 + L * (a * (D[r] - rho * G[p][r]) - s) / w[r]
        worst = min(worst, f.min())
        tot += (w[r] * np.log(f)).sum()
    return tot, worst


rng = np.random.default_rng(SEED)
out = []
low = 9.0


def study(pl, D, G, prior, a, tag):
    global low
    S = Stat(pl, a, D, G, prior)
    for T in (rng.uniform(-0.4, -0.05), 0.0, rng.uniform(0.02, 0.3)):
        bd = S.parts(T)
        for k, pr in enumerate(pl.pairs):
            p, lam, cap, U, na, bb, lost, Cr, st = pr
            m = len(U) - bb
            nh = np.diff(st).astype(float)
            y = pl.n * T + lost + bb
            best = 1e9
            arg = None
            if m <= 0:
                continue
            R = a * (D - G[p])
            amb = U[:na]

            def f(sh, slack, mode):
                global low
                s0 = (y - (nh * sh).sum()) / m - slack
                if not -1 <= s0 <= 1 or np.any(np.abs(sh) > 1):
                    return 1e9
                if bb:
                    o = np.argsort((R[amb] - s0) * (1 if mode else -1))
                    B = amb[o[-bb:]]
                else:
                    B = np.zeros(0, int)
                v, wst = direct(pl, pr, a, D, G, s0, sh, B)
                low = min(low, wst)
                return v

            for t in range(16):
                sh = np.clip(
                    (
                        rng.uniform(-1, 1, len(nh))
                        if t % 2
                        else np.where(
                            rng.random(len(nh)) < 0.5,
                            -1 + rng.exponential(0.05, len(nh)),
                            rng.uniform(-0.6, 0.9, len(nh)),
                        )
                    ),
                    -1,
                    1,
                )
                sl = 0.0 if t % 4 else rng.exponential(0.03)
                mode = t % 2
                v = f(sh, sl, mode)
                step = 0.2
                for it in range(25 if len(nh) else 1):  # random local search
                    c = np.clip(
                        sh + step * rng.standard_normal(len(nh)) * (rng.random(len(nh)) < 0.5),
                        -1,
                        1,
                    )
                    u = f(c, sl, mode)
                    if u < v:
                        sh, v = c, u
                    else:
                        step *= 0.88
                best = min(best, v)
            if best < 1e8:
                out.append(best - bd[k])
            if best < bd[k] - 1e-9:
                print("VIOLATION", tag, T, k, best, bd[k], flush=True)


for key in (("full",), ("mask", 256), ("mask", 640), ("id", 640)):
    I = info(*key)
    for rep in range(2):
        X, W = draw(rng)
        D = np.clip(
            rng.uniform(-0.2, 0.3) + rng.uniform(-0.7, 0.7) * peer(P0, X, W) + 0.05 * X, -1, 1
        )
        study(I.plan, D, I.learned(X, W, D), PRIOR, rng.choice([-1.0, 1.0]), key)
for s in (2, 4, 8):
    S_ = dsetup(s)
    X = rng.choice([-1.0, 1.0], n)
    W = rng.choice([-1.0, 1.0], (n, s))
    z = np.where(S_["P"] >= 0, X[np.maximum(S_["P"], 0)], W).mean(1)
    study(
        S_["plan"],
        np.clip(rng.uniform(-0.1, 0.4) + E2 + A2 * X + B2 * z, -1, 1),
        np.outer(GRID_B, z),
        PRB,
        1.0,
        ("slots", s),
    )
out = np.array(out)
print(
    "cases",
    len(out),
    "smallest (product minus bound) %.4f" % out.min(),
    "median %.3f" % np.median(out),
    "smallest factor %.4f" % low,
)
