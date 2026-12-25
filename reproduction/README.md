# Reproducing the network and audit experiments

[Manuscript](../manuscript.pdf) · [Supplement](../supplement.pdf) · [Replication guide](../replication-code/README.md) · [Download the replication package](../replication-code.zip)

## Current manuscript

Use the [paper's code](../replication-code/) for the revised results. The [group estimates](../replication-code/out/main_power.csv), [Table 2](../replication-code/out/table2.csv) and [Table S15 sensitivity analysis](../replication-code/out/split_seeds.csv) are available without downloading data. To rebuild the tables from the repository root, run `cd replication-code` followed by `python make_tables.py`.

## Earlier reconstruction

This directory preserves the AI-assisted reconstruction made before the revised replication package was available. [Results](results/) and [deterministic comparisons](results/verification.csv) refer to that implementation. The two implementations agree on the exact power benchmarks, 20.029% for the optimised range procedure and 87.039% for the known-law procedure, at an absolute effect of 0.15 with complete nominations.

| Procedure at an absolute effect of 0.15 | First fold | Power | Monte Carlo SE in percentage points |
|---|---:|---:|---:|
| Manuscript, Table 2 | 133 | 75.885% | 0.336 |
| Reconstruction, closest block boundary | 69 | 79.089% | 0.308 |
| Reconstruction, first boundary at or above 2% | 133 | 76.764% | 0.284 |

With the block order from seed 11, the cumulative row count jumps from 69 to 133 around the target of 80.78. The paper cuts at the first boundary at or above each cumulative target. It draws assignments with seed `[8101, group]` and uses the grids in [settings.json](../replication-code/design/settings.json). The reconstruction uses seed 20261225 and different grids. The [comparison script](../replication-code/compare_reconstruction.py) crosses the three choices. Its [group-level results](../replication-code/out/reconstruction.csv) account for the differences in the table.

![Power curves and adaptive fold sensitivity](results/power.svg)

## Run the earlier reconstruction from the repository root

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
