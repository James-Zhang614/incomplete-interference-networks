"""Writes everything that is fixed before the simulated assignments, so that Table 2 can be checked assignment by assignment.
design/folds.csv          block, fold and fractional weight of every row in the four settings with one network
design/folds_uniform.csv  folds of all rows when nominations are hidden uniformly; each of the 64 groups has its own network
design/signs.csv          SHA-256 of the 256 sign vectors (X, W) of each group, as signed bytes in the order drawn
design/settings.json      seeds, stakes, numerical grids, checksums of the nominations and versions
Rows are the vertices 0 to 4038 of the public file.  Folds are numbered 1 to 4, and 0 marks a row known to be exceptional.
Usage: python save_design.py"""

import csv, hashlib, json, platform
import numba, scipy
from common import *

sha = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
os.makedirs("design", exist_ok=True)
SETTINGS = {
    "full": ("full", 0),
    "hub256": ("mask", 256),
    "hub640": ("mask", 640),
    "id640": ("id", 640),
}
nets = {k: Info(*v) for k, v in SETTINGS.items()}
with open("design/folds.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["row"] + [f"{c}_{k}" for k in nets for c in ("block", "fold", "weight")])
    for i in range(n):
        row = [i]
        for I in nets.values():
            on = I.keep[i]
            row += [I.block[i], I.F[i] + 1 if on else 0, f"{I.w[i]:.12g}" if on else ""]
        w.writerow(row)
with open("design/folds_uniform.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["hidden", "group", "folds_of_rows_0_to_4038"])
    for b in (256, 640):
        for g in range(64):
            w.writerow([b, g, "".join(map(str, Info("mask", b, order=uniform_order(g)).F + 1))])
with open("design/signs.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["group", "seed", "sha256"])
    for g in range(64):
        rng = np.random.default_rng([8101, g])
        w.writerow(
            [g, f"[8101, {g}]", sha(np.array([draw(rng) for _ in range(256)], dtype=np.int8))]
        )
json.dump(
    {
        "rows": n,
        "fold rule": "blocks numbered by their smallest row; order numpy.random.default_rng(11).permutation(number of blocks); "
        "a block joins the next fold once the rows before it reach 2, 8 and 30 per cent of all 4039 rows",
        "rows per fold": {k: np.bincount(I.F[I.keep]).tolist() for k, I in nets.items()},
        "blocks": {k: int(I.block.max()) + 1 for k, I in nets.items()},
        "stakes": {k: I.lam.tolist() for k, I in nets.items()},
        "probabilities of the zero and the fitted prediction": PRIOR.tolist(),
        "bound on the prediction": CAPS[1],
        "share of the product with stake +lambda": PLUS,
        "log of the cutoff 40": LOG40,
        "grid of the main group": {
            "multiples of 1/(lambda m) below the lower and above the upper trimmed mean": OFF.tolist(),
            "equally spaced points between the trimmed means": 6,
            "end points": [-1, 1],
        },
        "grid of the classes, besides the kinks": BASE.tolist(),
        "grid of the multiplier gamma": MU.tolist(),
        "seeds": {
            "nominations": 9817,
            "ties in the hub order": 707,
            "uniform deletion orders": "[2026, group]",
            "block order": 11,
            "assignments": "[8101, group]",
        },
        "sha256": {
            "nominations, int64, -1 for none": sha(P0.astype(np.int64)),
            "hub order, int64": sha(HO.astype(np.int64)),
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "numba": numba.__version__,
            "machine": platform.machine(),
        },
    },
    open("design/settings.json", "w"),
    indent=1,
)
