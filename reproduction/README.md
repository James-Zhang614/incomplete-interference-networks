# Reproducing selected network and audit experiments

[Manuscript](../manuscript.pdf) · [Supplement](../supplement.pdf) · [Results](results/) · [Deterministic comparisons](results/verification.csv)

The original experiment archive was unavailable. This AI-assisted implementation reconstructs selected calculations from the revised paper and supplement. The strongest agreement is for the exact power benchmarks. The adaptive result is sensitive to the construction of training folds.

## What changed when the calculation was repeated?

At an absolute effect of 0.15 with complete nominations, the optimized range method has power 20.029% and the known-law method has power 87.039%, both matching Table 2. The adaptive method gives the following estimates on matched assignments.

| Fold construction | First fold | Power | Monte Carlo SE in percentage points |
|---|---:|---:|---:|
| Manuscript, Table 2 | Unspecified size | 75.885% | 0.336 |
| Closest cumulative block boundary to 2% | 69 | 79.089% | 0.308 |
| First cumulative block boundary at or above 2% | 133 | 76.764% | 0.284 |

Both implementations use the block order from seed 11 and keep each connected component intact. In this ordering, the cumulative row count jumps from 69 to 133 around the target of 80.78. Changing the rounding convention changes the estimate by 2.33 percentage points. Neither estimate exactly reproduces the original. The larger discrepancy exceeds what the reported Monte Carlo errors alone would suggest. The original fold membership, assignment stream and numerical grids would be needed to identify the remaining difference. No parameters were fitted to the published powers.

![Power curves and adaptive fold sensitivity](results/power.svg)

## Run from the repository root

Tested with Python 3.12 on Linux. The exact distribution uses GMP through gmpy2.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r reproduction/requirements.txt
python reproduction/run_all.py
python reproduction/test_pipeline.py
```

The first run downloads the public edge list and checks its SHA-256 digest. Use `--offline` on later runs, or `--offline --data-dir PATH` if the file is stored elsewhere. The default location is `reproduction/data/facebook_combined.txt.gz`. The default command recomputes the experiments and overwrites the aggregate files. The optional `--reuse-simulations` flag keeps existing adaptive and deletion summaries for replotting. It skips those two simulations. The five [small tests](test_pipeline.py) can run directly on a checkout without downloading the graph.

## Evidence by experiment

| Output | Implementation and checks |
|---|---|
| [Table 1 non-audit columns](../checks/) | Conditional binomial enumeration. The original checks compare 45 entries across nine designs. |
| [Table 1 audit columns](results/table1_audit.csv) | [Random audits](audits.py) use 8,192 paired draws per design with seed 20261224. The code inverts a hypergeometric tail, keeps verified clean rows, trims the unaudited observations and solves product limits by bisection. Power averages positive and negative shifts. The paper's estimates and Monte Carlo errors appear alongside the new draws. |
| [Table 2 complete nominations](results/table2_exact.csv) | [Graph reconstruction](graph.py) and [integer polynomial counts](exact.py) give the sign distribution. The exact critical value is 7,573. The 23 checks cover graph properties, the optimization bracket and selected lengths and powers. The feasible upper cost is 81,549.489, inside the paper's certificate. The numerical dual check uses floating point. |
| [Table 2 adaptive sensitivity](results/table2_adaptive.csv) | [Adaptive rule](adaptive.py) and [two fold conventions](sensitivity.py). Each uses 64 groups of 256 sign vectors, seed 20261225 and both test directions. Standard errors use variation between group means. |
| [Table S10](results/tableS10.csv) | [Deletion experiments](deletions.py) use the degree rule, six budgets, two deletion mechanisms, 4,096 assignments and seed 20261226. Power is evaluated at an absolute shift of 0.25. Exact count probabilities serve as a control variate for trimming. Hub ties and uniform deletion orders use a fresh random stream. |

For the adaptive experiment the outcome is exactly linear in an intercept and the two signs. The code checks that the first training fold contains at least three distinct sign pairs on every draw. Under that condition the earlier-fold regression recovers slopes 0.05 and 0.70 exactly. The code uses this identity only in the noiseless, complete-network setting. For the lower bound in S8.4 it uses a grid of nonnegative dual multipliers, chooses a multiplier at each main-cell midpoint and minimizes the corresponding chord mixture over the whole cell. It applies the curvature correction on cells with clipped stakes. This conservative numerical implementation can differ from an exhaustive grid search.

## Data and limits

The undirected edge list is from [Stanford SNAP, Social circles: Facebook](https://snap.stanford.edu/data/ego-Facebook.html), collected by Jure Leskovec and Julian McAuley, *Learning to Discover Social Circles in Ego Networks*, NeurIPS 2012. Only the anonymized graph is used. Nominations, treatment assignments and outcomes are simulated. No raw edge lists, sign vectors or individual records are redistributed.

The deterministic checks are separate from the simulations. This reconstruction does not cover the school or household applications, the full set of masked adaptive methods, or every other figure and supplemental table. No independent external review is implied.
