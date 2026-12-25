"""Why Table 2 has 75.885 and the public reconstruction 76.764 or 79.089 per cent for the adaptive rule at |delta| = 0.15.
Crosses the two programs, the two ways to cut the folds and the two streams of sign vectors, 64 x 256 assignments each.
Writes out/reconstruction.csv with one row per group.  Usage: python compare_reconstruction.py"""

import csv, time
from common import *
from multiprocessing import Pool
import reconstruction as other

GROUPS, REP, SHIFT = 64, 256, 0.15
FULL = {rule: Info("full", split=rule) for rule in ("reach", "nearest")}
WEIGHT = other.weights(other.incidence(P0))[0]
STAKE = math.sqrt(2 * 3.68888 / (1 / WEIGHT).sum())
CUTS = {rule: other.folds(P0, rule) for rule in FULL}
assert all(
    np.array_equal(CUTS[rule], FULL[rule].F) for rule in FULL
)  # both programs form the same folds
STREAM = np.random.SeedSequence(20261225).spawn(GROUPS)


def signs(stream, g):
    if stream == "paper":
        rng = np.random.default_rng([8101, g])
        return [draw(rng) for _ in range(REP)]
    code = other.draw(P0, CUTS["nearest"], STREAM[g], REP)
    return list(zip(2.0 * (code % 2) - 1, 2.0 * (code // 2) - 1))


def run(job):
    stream, g = job
    S = signs(stream, g)
    code = np.array([(x + 1) // 2 + (peer(P0, x, w) + 1) for x, w in S]).astype(np.int8)
    rows = []
    for rule, I in FULL.items():
        hit = 0
        for x, w in S:
            D = SHIFT + 0.05 * x + 0.70 * peer(P0, x, w)
            hit += any(s(0.0) > LOG40 for s in I.adaptive(x, w, D))
        rows.append([stream, g, rule, "paper", hit / REP])
        reject = np.zeros(REP, bool)
        for a in (1, -1):
            total = np.full(REP, -np.inf)
            for cap, prob in zip(CAPS, PRIOR):
                for j in range(3):
                    f = other.Product(WEIGHT, CUTS[rule], STAKE * 3**j, cap, a * SHIFT)
                    total = np.logaddexp(
                        total, math.log(prob / 3) + f(code if a == 1 else 3 - code)
                    )
            reject |= total > math.log(40)
        rows.append([stream, g, rule, "reconstruction", reject.mean()])
    return rows


if __name__ == "__main__":
    t = time.time()
    jobs = [(s, g) for s in ("paper", "reconstruction") for g in range(GROUPS)]
    with Pool(4) as P, open("out/reconstruction.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["signs", "group", "folds", "program", "power"])
        for rows in P.imap(run, jobs):
            w.writerows(rows)
    print(f"{time.time()-t:.0f}s")
