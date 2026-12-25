"""Table 2 and Figure 3(a,b): 64 groups of 256 assignments, common to all rules and shifts.  Usage: python exp_main.py {power|length}
Power is counted separately at each of the eleven shifts and in both directions for every assignment.  The statistics of the
adaptive rule are kept in statistics/, one file per setting: group x assignment x shift x direction, reject above log 40.
"""

import sys, csv, time
from common import *
from shifts import shifted
from multiprocessing import Pool

CFG = [
    ("full", 0, "hub"),
    ("mask", 256, "hub"),
    ("mask", 640, "hub"),
    ("id", 640, "hub"),
    ("mask", 256, "uniform"),
    ("mask", 640, "uniform"),
]
GROUPS, REP, REPL = 64, 256, 32
INFO = {}


def get(c, g):
    if c[2] == "hub":
        if c not in INFO:
            INFO[c] = Info(c[0], c[1])
        return INFO[c]
    return Info(c[0], c[1], order=uniform_order(g))


def power(job):
    c, g = job
    I = get(c, g)
    rng = np.random.default_rng([8101, g])
    R = np.zeros((3, len(SH)))
    E = np.empty((REP, len(SH), 2))
    for r in range(REP):
        X, W = draw(rng)
        base = 0.05 * X + 0.70 * peer(P0, X, W)
        G = I.learned(X, W, base)  # slopes do not depend on the common shift
        both = shifted(I.plan, SH, base, G, PRIOR)
        for j, d in enumerate(SH):
            D = d + base
            E[r, j] = [s(0.0) for s in both[j]]
            R[1, j] += excl0(I.fixed_limits(X, W, D))
            R[2, j] += excl0(I.range_limits(D))
    R[0] = (E > LOG40).any(2).sum(0)
    return c, g, R / REP, E


def length(job):
    c, g = job
    I = get(c, g)
    rng = np.random.default_rng([8101, g])
    L = np.zeros(3)
    for _ in range(REPL):
        X, W = draw(rng)
        D = 0.05 * X + 0.70 * peer(P0, X, W)
        s = I.adaptive(X, W, D)
        L[0] += -s[1].limit() - s[0].limit()
        a = I.fixed_limits(X, W, D)
        L[1] += a[1] - a[0]
        a = I.range_limits(D)
        L[2] += a[1] - a[0]
    return c, g, L / REPL, None


if __name__ == "__main__":
    what = sys.argv[1]
    f = power if what == "power" else length
    jobs = [(c, g) for c in CFG for g in range(GROUPS)]
    t = time.time()
    names = ("Adaptive", "Fixed prediction", "Range")
    keep = []
    os.makedirs("statistics", exist_ok=True)
    with Pool(4) as P, open(f"out/main_{what}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["info", "b", "mask", "group", "rule"]
            + ([f"{d:.3f}" for d in SH] if what == "power" else ["length"])
        )
        for k, (c, g, R, E) in enumerate(P.imap(f, jobs)):
            for r in range(3):
                w.writerow([*c, g, names[r], *(np.atleast_1d(R[r]))])
            fh.flush()
            if what == "power":
                keep.append(E)
                if g == GROUPS - 1:
                    E = np.array(keep)
                    keep = []
                    np.save("statistics/{}{}{}.npy".format(*c), E)
                    # an assignment is counted here if some shift is not rejected although a smaller one is
                    up = E[..., 0] > LOG40
                    back = int((up[..., :-1] & ~up[..., 1:]).any(2).sum())
                    print(
                        *c,
                        "assignments",
                        up.shape[0] * up.shape[1],
                        "| rejection reversed at a larger shift:",
                        back,
                        "| rejections in the direction opposite to the shift:",
                        int((E[..., 1] > LOG40).sum()),
                        "| smallest increase of the statistic between neighbouring shifts: %.4f"
                        % np.diff(E[..., 0], axis=2).min(),
                        flush=True,
                    )
            if k % 32 == 31:
                print(k + 1, "/", len(jobs), f"{time.time()-t:.0f}s", flush=True)
