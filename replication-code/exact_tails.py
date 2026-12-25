"""Exact tail probabilities behind Table 2 (complete nominations and known exceptional rows), and Taper on the simulated assignments.
Writes out/main_exact.csv and out/main_taper.csv at all eleven shifts."""

import csv, numpy as np, math
from common import *

SHIFT = SH
ROWS = []


def show(setting, rule, length, power):
    power = [float(v) for v in power]
    ROWS.append([setting, rule, length, *power])
    print(setting, rule, length, [round(v, 4) for v in power])


def dist(a):
    """law of sum a_j s_j over fair signs, by the generating function prod (1+z^a_j)/2; returns P(sum = 2t-S)"""
    a = np.asarray(a, int)
    S = a.sum()
    p = np.zeros(S + 1)
    p[0] = 1.0
    top = 0
    for x in np.sort(a):
        q = p[: top + 1].copy() * 0.5
        p[: top + 1] = q
        p[x : top + 1 + x] += q
        top += x
    return S, p


def tail(S, p, c):
    """P(sum > c) with sums 2t-S"""
    t0 = math.floor((c + S) / 2) + 1
    return p[max(t0, 0) :].sum() if t0 <= S else 0.0


if __name__ == "__main__":
    k = np.bincount(P0[P0 >= 0], minlength=n)
    a = np.concatenate([1 + 14 * k, 14 * np.ones((P0 < 0).sum(), int)])
    S, p = dist(a)
    print("S", S, "mass", p.sum())
    A, r = incidence(P0)
    w, Q, _, _ = optimal_weights(A)
    R = math.sqrt(2 * LOG40 * Q)

    def two(c, d):
        return 100 * (tail(S, p, 20 * (c - n * d)) + tail(S, p, 20 * (c + n * d)))

    show("Full", "Optimal", 2 * R / n, [two(R, d) for d in SHIFT])
    d = 1 / degree_weights(A)
    show(
        "Full",
        "Degree weights",
        2 * math.sqrt(2 * LOG40 * d.sum()) / n,
        [two(math.sqrt(2 * LOG40 * d.sum()), e) for e in SHIFT],
    )
    r0 = next(r_ for r_ in range(7000, 8000) if 2 * tail(S, p, r_) <= 0.05)
    show("Full", "Law", 2 * r0 / (20 * n), [two(r0 / 20, d) for d in SHIFT])
    sig = math.sqrt((a**2).sum()) / 20
    show(
        "Full",
        "Known variance",
        2 * math.sqrt(2 * LOG40) * sig / n,
        [two(math.sqrt(2 * LOG40) * sig, d) for d in SHIFT],
    )
    # known exceptional rows, b=640
    hid = HO[:640]
    kv = np.bincount(np.delete(P0, hid)[np.delete(P0, hid) >= 0], minlength=n)
    keep = np.ones(n, bool)
    keep[hid] = False
    pv = P0.copy()
    pv[hid] = -1
    a2 = np.concatenate([keep.astype(int) + 14 * kv, 14 * np.ones((P0 < 0).sum(), int)])
    S2, p2 = dist(a2[a2 > 0])
    A2, _ = incidence(pv, keep)
    w2, Q2, _, _ = optimal_weights(A2)
    R2 = math.sqrt(2 * LOG40 * Q2) + 640
    both = lambda d: (
        tail(S2, p2, 20 * (R2 - (n - 640) * d)) + tail(S2, p2, 20 * (R2 + (n - 640) * d))
    )
    show("Hub 640", "ID optimal", 2 * R2 / n, [100 * both(d) for d in SHIFT])
    # Visible at .25: at most 46 hidden rows with W=1 and nominee sign -1
    m = np.sort(np.bincount(P0[hid], minlength=n))
    m = m[m > 0]
    print("hidden recipients", m)
    pg = np.ones(1)
    from math import comb

    for x in m:
        q = np.array([comb(int(x), j) * 0.5 ** int(x) for j in range(int(x) + 1)]) * 0.5
        q[0] += 0.5
        pg = np.convolve(pg, q)
    print("Visible .25", 100 * pg[:47].sum())
    # Taper
    T = math.sqrt(2 * LOG40)
    lo, hi = 0.0, 1e6
    g = lambda z: np.minimum(w, 1 / (z * z * w)).sum()
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if g(mid) > T * T else (lo, mid)
    x = np.minimum(1.0, lo * w) if w.sum() > T * T else np.zeros(n)
    rad = ((1 - x).sum() + T * math.sqrt((x * x / w).sum())) / n
    out = np.zeros((64, len(SHIFT)))
    for gr in range(64):
        rng = np.random.default_rng([8101, gr])
        for _ in range(256):
            X, W = draw(rng)
            base = 0.05 * X + 0.70 * peer(P0, X, W)
            m0 = (x * base).mean()
            for j, dd in enumerate(SHIFT):
                out[gr, j] += abs(m0 + dd * x.mean()) > rad
    out /= 256
    print("Taper", 2 * rad, (100 * out.mean(0)).round(3), (100 * out.std(0, ddof=1) / 8).round(3))
    head = [f"{d:.3f}" for d in SHIFT]
    with open("out/main_exact.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["setting", "rule", "length"] + head)
        w.writerows(ROWS)
    with open("out/main_taper.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "length"] + head)
        w.writerows([[g, 2 * rad, *out[g]] for g in range(64)])
