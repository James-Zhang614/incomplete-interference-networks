"""Does the split into folds matter?  Every split sees the 64 x 256 assignments of Table 2.
python exp_split.py rules   cuts at the nearest block boundary instead of the first one at or above the target, for the block
                            order of seed 11, complete nominations and all eleven shifts; run exp_main.py power first
python exp_split.py seeds   block orders from the seeds 101 to 120, fixed before the runs, next to seed 11 (Table S15)
"""

import sys, csv, time
from common import *
from shifts import shifted
from multiprocessing import Pool

GROUPS, REP, REPL = 64, 256, 32
SEEDS = range(101, 121)
SETTING = {"full": (("full", 0), 0.15), "hub256": (("mask", 256), 0.25)}
SPLIT = [(11, "reach"), (11, "nearest")] + [(s, "reach") for s in SEEDS]
ONE = np.ones(1)
NET = {}


def setup(setting):
    """the network and the folds of every split; the products without a prediction are common to all splits"""
    if setting not in NET:
        I = Info(*SETTING[setting][0])
        F = [folds(I.block, n, seed=s, rule=r) for s, r in SPLIT]
        NET[setting] = I, F, *(Plan(I.w, I.st, I.b, I.lam, (c,)) for c in CAPS)
    return NET[setting]


def average(u, v):
    """log of the averaged product from its parts without and with a prediction"""
    u, v = math.log(PRIOR[0]) + u, math.log(PRIOR[1]) + v
    return max(u, v) + math.log1p(math.exp(-abs(u - v)))


def limit(zero, fitted, it=24):
    lo, hi = -1.0, 1.0
    if average(zero(-1.0 + 1e-9), fitted(-1.0 + 1e-9)) <= LOG40:
        return -1.0
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if average(zero(mid), fitted(mid)) > LOG40 else (lo, mid)
    return lo


def seeds(job):
    setting, g = job
    I, F, without, with_ = setup(setting)
    d = (0.0, SETTING[setting][1])
    rng = np.random.default_rng([8101, g])
    R = np.zeros((len(F), 2))
    L = np.zeros(len(F))
    for r in range(REP):
        X, W = draw(rng)
        base = 0.05 * X + 0.70 * peer(P0, X, W)
        z = peer(I.p, X, W)
        zero = shifted(without, d, base, np.zeros((1, n)), ONE)
        for k, f in enumerate(F):
            fitted = shifted(with_, d, base, crossfit(base, f, [X, z], I.cert)[0][None], ONE)
            for j in range(2):
                R[k, j] += max(average(u(0.0), v(0.0)) for u, v in zip(zero[j], fitted[j])) > LOG40
            if r < REPL:
                L[k] -= sum(limit(u, v) for u, v in zip(zero[0], fitted[0]))
    return [[setting, g, *SPLIT[k], *(R[k] / REP), L[k] / REPL] for k in range(len(F))]


def rules(g):
    I = Info("full", split="nearest")
    rng = np.random.default_rng([8101, g])
    first = np.load("statistics/full0hub.npy", mmap_mode="r")[g]
    E = np.empty((REP, len(SH), 2))
    for r in range(REP):
        X, W = draw(rng)
        base = 0.05 * X + 0.70 * peer(P0, X, W)
        E[r] = [
            [s(0.0) for s in p] for p in shifted(I.plan, SH, base, I.learned(X, W, base), PRIOR)
        ]
    out = [("reach", first), ("nearest", E)]
    return [[g, k, *(e > LOG40).any(2).mean(0)] for k, e in out]


if __name__ == "__main__":
    what = sys.argv[1]
    t = time.time()
    if what == "seeds":
        with open("out/split_folds.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["setting", "seed", "rule", "fold1", "fold2", "fold3", "fold4"])
            for s in SETTING:
                for k, f in zip(SPLIT, setup(s)[1]):
                    w.writerow([s, *k, *np.bincount(f, minlength=4)])
        jobs = [(s, g) for s in SETTING for g in range(GROUPS)]
        head = ["setting", "group", "seed", "rule", "miss_at_zero", "power", "length"]
    else:
        jobs = list(range(GROUPS))
        head = ["group", "rule"] + [f"{d:.3f}" for d in SH]
    with Pool(4) as P, open(f"out/split_{what}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        for i, rows in enumerate(P.imap({"seeds": seeds, "rules": rules}[what], jobs)):
            w.writerows(rows)
            fh.flush()
            if i % 16 == 15:
                print(i + 1, "/", len(jobs), f"{time.time()-t:.0f}s", flush=True)
