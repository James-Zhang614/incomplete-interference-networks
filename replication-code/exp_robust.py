"""Supplementary experiments for the adaptive rule.
python exp_robust.py coef      fixed prediction .70, true peer coefficient varied
python exp_robust.py source    heterogeneous responses; prediction from historical samples, from earlier blocks, reversed, none
python exp_robust.py density   more nominations per row; mixture over a fixed grid of coefficients, no sample splitting
python exp_robust.py null      rejection of the true target under schedules built to defeat the rules
"""

import sys, csv, time
from common import *
from multiprocessing import Pool

NP = int(os.environ.get("NP", "2"))
GR = 16
REP = 256
REPL = 32
cache = {}


def info(*k):
    if k not in cache:
        cache[k] = Info(*k)
    return cache[k]


def rej2(I, D, G, plan=None, prior=PRIOR):
    """both directions, whatever the sign of the mean (used for all rejection rates at a true target)"""
    p = plan or I.plan
    return Stat(p, 1.0, D, G, prior)(0.0) > LOG40 or Stat(p, -1.0, D, G, prior)(0.0) > LOG40


def rej(I, D, G, plan=None, prior=PRIOR):
    """skips a direction opposed by the raw mean; this can only lower the reported power"""
    m = D.mean()
    p = plan or I.plan
    return (m > -0.02 and Stat(p, 1.0, D, G, prior)(0.0) > LOG40) or (
        m < 0.02 and Stat(p, -1.0, D, G, prior)(0.0) > LOG40
    )


def ln(I, D, G, plan=None, prior=PRIOR):
    p = plan or I.plan
    return -Stat(p, -1.0, D, G, prior).limit() - Stat(p, 1.0, D, G, prior).limit()


# ---------------------------------------------------------------- coefficient
COEF = (0.70, 0.695, 0.69, 0.675, 0.65, 0.60, 0.50, 0.25, 0.0, -0.25, -0.50, -0.70)


def coef(g):
    rng = np.random.default_rng([8201, g])
    out = []
    F, H = info("full"), info("mask", 256)
    R = np.zeros((len(COEF), 6))
    L = np.zeros((len(COEF), 6))
    for r in range(REP):
        X, W = draw(rng)
        zf, zh = peer(P0, X, W), peer(P0, X, W)
        for j, be in enumerate(COEF):
            base = 0.05 * X + be * zf
            for k, (I, d) in enumerate(((F, 0.20), (H, 0.25))):
                D = d + base
                R[j, 3 * k] += rej(I, D, I.learned(X, W, D))
                R[j, 3 * k + 1] += excl0(I.fixed_limits(X, W, D))
                R[j, 3 * k + 2] += excl0(I.range_limits(D))
                if r < REPL:
                    a = I.fixed_limits(X, W, base)
                    b = I.range_limits(base)
                    L[j, 3 * k] += ln(I, base, I.learned(X, W, base))
                    L[j, 3 * k + 1] += a[1] - a[0]
                    L[j, 3 * k + 2] += b[1] - b[0]
    return [[g, be, *(R[j] / REP), *(L[j] / REPL)] for j, be in enumerate(COEF)]


# ---------------------------------------------------------------- where the prediction comes from
r0 = np.random.default_rng(77)
AI = r0.uniform(-0.1, 0.1, n)
BI = r0.uniform(0.2, 0.6, n)
EI = r0.uniform(-0.05, 0.05, n)
EI -= EI.mean()


def history(rng, m):
    x, z = rng.choice([-1.0, 1.0], m), rng.choice([-1.0, 1.0], m)
    d = (
        0.1
        + rng.uniform(-0.05, 0.05, m)
        + rng.uniform(-0.1, 0.1, m) * x
        + rng.uniform(0.2, 0.6, m) * z
    )
    th = np.linalg.lstsq(np.column_stack([np.ones(m), x, z]), d, rcond=None)[0][1:]
    return th * min(1.0, 0.8 / np.abs(th).sum())


SRC = (
    "None",
    "Historical, 25",
    "Historical, 100",
    "Historical, 400",
    "Historical, 1600",
    "Earlier blocks",
    "Mean coefficients",
    "Reversed sign",
)


def source(g):
    rng = np.random.default_rng([8301, g])
    F, H = info("full"), info("mask", 256)
    R = np.zeros((len(SRC) + 1, 4))
    L = np.zeros((len(SRC) + 1, 2))
    S = np.zeros(len(SRC) + 1)
    for r in range(REP):
        X, W = draw(rng)
        base = EI + AI * X + BI * peer(P0, X, W)
        th = (
            [np.zeros(2)]
            + [history(rng, m) for m in (25, 100, 400, 1600)]
            + [None, np.array([0.0, 0.4]), np.array([0.0, -0.4])]
        )
        for k, (I, ds) in enumerate(((F, (0.15, 0.20)), (H, (0.20, 0.25)))):
            z = peer(I.p, X, W)
            learn = I.learned(X, W, base)
            for j, t in enumerate(th):
                G = learn if t is None else np.vstack([np.zeros(n), t[0] * X + t[1] * z])
                for q, d in enumerate(ds):
                    R[j, 2 * k + q] += rej(I, d + base, G)
                if k == 0:
                    S[j] += ((base - G[1]) ** 2).mean()
                if r < REPL:
                    L[j, k] += ln(I, base, G)
            for q, d in enumerate(ds):
                R[-1, 2 * k + q] += excl0(I.range_limits(d + base))
            if r < REPL:
                a = I.range_limits(base)
                L[-1, k] += a[1] - a[0]
    return [
        [
            g,
            s,
            math.sqrt(S[j] / REP) if j < len(SRC) else float("nan"),
            *(R[j] / REP),
            *(L[j] / REPL),
        ]
        for j, s in enumerate(SRC + ("Range interval",))
    ]


# ---------------------------------------------------------------- density
E = edges()
up = [[] for _ in range(n)]
dn = [[] for _ in range(n)]
for x, y in E:
    up[x].append(y)
    dn[y].append(x)
NB = [np.array(sorted(a) + sorted(b)) for a, b in zip(up, dn)]
SD = np.sqrt(np.array([len(x) for x in NB], float))


def slots(s, seed=4111):
    r = np.random.default_rng(seed)
    P = -np.ones((n, s), np.int64)
    for i in range(n):
        a = np.flatnonzero(r.random(s) < 0.75)
        k = min(len(a), len(NB[i]))
        if k:
            q = SD[NB[i]]
            P[i, a[:k]] = r.choice(NB[i], size=k, replace=False, p=q / q.sum())
    return P


r1 = np.random.default_rng(78)
A2 = r1.uniform(-0.05, 0.05, n)
B2 = r1.uniform(0.2, 0.5, n)
E2 = r1.uniform(-0.05, 0.05, n)
E2 -= E2.mean()
GRID_B = np.array([0.0, 0.2, 0.4, 0.6])
PRB = np.ones(4) / 4
DSH = np.arange(0, 0.41, 0.05)
SL = (1, 2, 4, 8)
dens = {}


def dsetup(s):
    if s not in dens:
        P = slots(s)
        i, j = np.nonzero(P >= 0)
        A = sp.csr_matrix(
            (
                np.ones(n + len(i)),
                (np.concatenate([np.arange(n), i]), np.concatenate([np.arange(n), P[i, j]])),
            ),
            shape=(n, n),
        )
        A.data[:] = 1
        w, Q, lo, _ = optimal_weights(A, tol=1e-5)
        k = np.asarray(A.sum(0)).ravel()
        top = np.argsort(-k)[:4]
        M = np.stack([A[:, t].toarray().ravel() > 0 for t in top])
        f = [(1 - 0.5 ** M[:J].sum(0)).mean() for J in (1, 2, 3, 4)]
        # attenuated range rule with these weights (S8.2)
        T = math.sqrt(2 * LOG40)
        lo_, hi_ = 0.0, 1e6
        g = lambda zz: np.minimum(w, 1 / (zz * zz * w)).sum()
        if w.sum() <= T * T:
            x = np.zeros(n)
        else:
            for _ in range(200):
                mid = 0.5 * (lo_ + hi_)
                lo_, hi_ = (mid, hi_) if g(mid) > T * T else (lo_, mid)
            x = np.minimum(1.0, lo_ * w)
        rad = ((1 - x).sum() + T * math.sqrt((x * x / w).sum())) / n
        dens[s] = dict(
            P=P,
            w=w,
            V=Q / n**2,
            k=int(k.max()),
            ceil=[q / (1 - q) for q in f],
            plan=Plan(w, np.zeros(n, np.int64), 0, stakes(w), tuple(GRID_B)),
            x=x,
            rad=rad,
        )
    return dens[s]


def history2(rng, s, m=100):
    """slopes from an independent historical sample of m units with the same number of nomination slots"""
    x = rng.choice([-1.0, 1.0], m)
    z = rng.choice([-1.0, 1.0], (m, s)).mean(1)
    d = (
        0.1
        + rng.uniform(-0.05, 0.05, m)
        + rng.uniform(-0.05, 0.05, m) * x
        + rng.uniform(0.2, 0.5, m) * z
    )
    th = np.linalg.lstsq(np.column_stack([np.ones(m), x, z]), d, rcond=None)[0][1:]
    return th * min(1.0, 0.8 / np.abs(th).sum())


def density(job):
    s, g = job
    S = dsetup(s)
    rng = np.random.default_rng([8401, s, g])
    R = np.zeros((4, len(DSH)))
    L = np.zeros(2)
    th = history2(rng, s)
    Ph = Plan(S["w"], np.zeros(n, np.int64), 0, stakes(S["w"]), (0.0, float(np.abs(th).sum())))
    rad = math.sqrt(2 * LOG40 * S["V"])
    m = 64
    for r in range(m):
        X = rng.choice([-1.0, 1.0], n)
        W = rng.choice([-1.0, 1.0], (n, s))
        z = np.where(S["P"] >= 0, X[np.maximum(S["P"], 0)], W).mean(1)
        base = E2 + A2 * X + B2 * z
        G = np.outer(GRID_B, z)
        Gh = np.vstack([np.zeros(n), th[0] * X + th[1] * z])
        for j, d in enumerate(DSH):
            D = d + base
            R[0, j] += rej(None, D, G, S["plan"], PRB)
            R[1, j] += abs(D.mean()) > rad
            R[2, j] += abs((S["x"] * D).mean()) > S["rad"]
            R[3, j] += rej(None, D, Gh, Ph, PRIOR)
        if r < 8:
            L += (ln(None, base, G, S["plan"], PRB), ln(None, base, Gh, Ph, PRIOR))
    return [
        [s, g, rule, *(R[q] / m), l]
        for q, (rule, l) in enumerate(
            (
                ("Adaptive, grid", L[0] / 8),
                ("Optimal", 2 * rad),
                ("Taper", 2 * S["rad"]),
                ("Adaptive, historical", L[1] / 8),
            )
        )
    ]


# ---------------------------------------------------------------- hostile nulls
def null(g):
    """the target is zero for every schedule below"""
    rng = np.random.default_rng([8501, g])
    F, H, U = info("full"), info("mask", 256), info("id", 256)
    out = np.zeros((5, 3))
    k = np.bincount(P0[P0 >= 0], minlength=n)
    top = np.argsort(-k)[:5]
    reads = np.zeros(n, bool)
    for t in top:
        reads |= P0 == t
    exc = np.zeros(n, bool)
    exc[HO[:256]] = True
    nr = reads.sum()
    d_trap = 0.5 * nr / (n - 0.5 * nr)
    trapped = [(P0 == t) for t in top]
    for r in range(REP):
        X, W = draw(rng)
        z = peer(P0, X, W)
        for q, I in enumerate((F, H, U)):
            out[0, q] += rej2(
                I, 0.05 * X + 0.70 * z, I.learned(X, W, 0.05 * X + 0.70 * z)
            )  # additive
            D = np.full(n, d_trap) + 0.05 * X
            for t, m in zip(top, trapped):
                D[m] = (
                    (d_trap + 0.05 * X[m]) if X[t] > 0 else -1.0
                )  # rows of five popular recipients collapse half the time
            out[1, q] += rej2(I, D, I.learned(X, W, D))
            coll = z > 0
            D = np.where(coll, 0.95, -0.95) * 1.0
            out[2, q] += rej2(I, D, I.learned(X, W, D))  # as noisy as possible, mean zero
            hi = np.where(W > 0, 1.0, -1.0)
            hi[P0 >= 0] = X[P0[P0 >= 0]]
            D = 0.5 * hi + 0.5 * X
            out[3, q] += rej2(I, D, I.learned(X, W, D))
            # exceptional rows look excellent with probability .95; the clean rows carry a constant effect that cancels their mean
            if I.kind != "full":
                good = (X[:14] > 0).dot(2.0 ** -np.arange(1, 15)) > 0.05
                m_ = 0.95 * 0.9 - 0.05
                c = -256 * m_ / (n - 256)
                D = np.full(n, c) + 0.05 * X + 0.3 * z
                D[exc] = 0.9 if good else -1.0
                out[4, q] += rej2(I, D, I.learned(X, W, D))
    return [
        [g, s, *(out[j] / REP)]
        for j, s in enumerate(
            (
                "additive",
                "five recipients collapse",
                "largest variance",
                "two inputs",
                "exceptional rows misleading",
            )
        )
    ]


if __name__ == "__main__":
    what = sys.argv[1]
    t = time.time()
    f = {"coef": coef, "source": source, "density": density, "null": null}[what]
    jobs = [(s, g) for s in SL for g in range(GR)] if what == "density" else list(range(GR))
    head = {
        "coef": [
            "group",
            "coef",
            "full_adaptive",
            "full_reference",
            "full_range",
            "hub_adaptive",
            "hub_visible",
            "hub_range",
            "len_full_adaptive",
            "len_full_reference",
            "len_full_range",
            "len_hub_adaptive",
            "len_hub_visible",
            "len_hub_range",
        ],
        "source": [
            "group",
            "source",
            "residual_rms",
            "full_15",
            "full_20",
            "hub_20",
            "hub_25",
            "len_full",
            "len_hub",
        ],
        "density": ["slots", "group", "rule"] + [f"{d:.2f}" for d in DSH] + ["length"],
        "null": ["group", "schedule", "full", "hub256", "id256"],
    }[what]
    if what == "density":
        with open("out/density_design.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "slots",
                    "sqrtV",
                    "max_readers",
                    "sum_w",
                    "ceil_.1",
                    "ceil_.2",
                    "ceil_.4",
                    "ceil_.8",
                ]
            )
            for s in SL:
                S = dsetup(s)
                w.writerow([s, math.sqrt(S["V"]), S["k"], S["w"].sum(), *S["ceil"]])
    with Pool(NP) as P, open(f"out/{what}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        for k, rows in enumerate(P.imap(f, jobs)):
            w.writerows(rows)
            fh.flush()
            print(k + 1, "/", len(jobs), f"{time.time()-t:.0f}s", flush=True)
