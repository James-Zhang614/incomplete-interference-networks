# Code for the revised numerical results

These scripts reproduce the results that are new or changed in the revision of "Finite-sample inference with incomplete
interference networks". All other tables come from the original archive.

| Script | Reproduces | Time (4 cores) |
|---|---|---|
| `exp_main.py power`, `exp_main.py length` | simulated rows of Table 2, Figure 3(a,b) | 12 min, 1 min |
| `exact_tails.py` | Law, Optimal, ID optimal and Taper in Table 2 | 10 s |
| `exp_split.py rules`, `exp_split.py seeds` | comparison of splits in S8.5 and Table S15 | 2 min, 25 min |
| `compare_reconstruction.py` | the three published values of the adaptive power at 0.15, see below | 5 min |
| `save_design.py` | `design/`: folds, weights, seeds and grids of Table 2 | 5 s |
| `constants.py` | constants in Theorem 4, Section 3.1, Section 5, S1.1, S1.2 and S7.2 | 10 s |
| `limits_lp.py` | Table S1 | 6 min |
| `check_prior.py` | checks of the prior in S1.1 and of the recorded nominations in S1.5 | seconds |
| `exp_robust.py coef` | Table S12, Figure 3(c) | 7 min |
| `exp_robust.py source` | Table S13 | 9 min |
| `exp_robust.py density` | Table S14, Figure 3(d) | 2 min |
| `exp_robust.py null` | schedules with target zero in S8.5 | 5 min |
| `exp_audit.py` | finite-sample comparison in S7.2 | a few minutes |
| `check_bound.py [seed]` | numerical check of the lower bound in S8.4 | 1 min |
| `check_grids.py` | power with refined grids, S8.4 | 5 min |
| `check_shifts.py` | `shifts.py` against `adaptive.py` | 10 s |
| `roots_school_intervals.py FILE` | school intervals in Section 7.1 and S9 | seconds |
| `make_tables.py` | prints Table 2, Tables S12 to S15 and Figure 3 from `out/` | 1 s |

`run_queue.py` runs all the friendship simulations in order and then prints the tables. `design.py`, `rules.py`, `adaptive.py`,
`shifts.py` and `common.py` are modules. `make_tables.py` writes one table of results, `out/table2.csv`, and takes both Table 2
and Figure 3(a,b) from it.

## What fixes the adaptive entries of Table 2

The adaptive rule has power 75.885 per cent at an absolute effect of 0.15 with complete nominations. Three choices fix this value.

1. **Folds.** Blocks are numbered by their smallest row and ordered by `numpy.random.default_rng(11).permutation`. A block joins the
   next fold once the rows before it reach 2, 8 and 30 per cent of all 4,039 rows, so every cut is the first block boundary at or
   above its target. The first target is 80.78 rows. The running count passes from 69 to 133, and the folds have 133, 193, 887 and
   2,826 rows. `design/folds.csv` lists the block, fold and weight of every row, and `design/folds_uniform.csv` the folds of the 128
   networks with uniform deletions.
2. **Signs.** Group g = 0, ..., 63 draws 256 pairs of sign vectors from `numpy.random.default_rng([8101, g])`. `design/signs.csv`
   holds a checksum for each group.
3. **Grids.** The statistic is the lower bound of Section S8.4, so its value depends on the grids for the candidate means and the
   multiplier. They are listed in `design/settings.json`.

Power is counted separately at each of the eleven shifts and in both directions for all 16,384 assignments of each of the six
settings. No assignment rejected at one shift and retained a larger one, and none rejected in the direction opposite to the shift.

## The public reconstruction

The reconstruction in the repository (commit 718b328) reports 76.764 per cent with cuts at or above the target and 79.089 per cent
with cuts at the nearest boundary. `compare_reconstruction.py` crosses the three choices and recovers all three published values.

| Signs | Cuts | Grids of the paper | Grids of the reconstruction |
|---|---|---|---|
| paper, `default_rng([8101, g])` | first boundary at or above the target | **75.885** | 76.892 |
| paper, `default_rng([8101, g])` | nearest boundary | 78.192 | 79.028 |
| reconstruction, `SeedSequence(20261225)` | first boundary at or above the target | 75.952 | **76.764** |
| reconstruction, `SeedSequence(20261225)` | nearest boundary | 78.302 | **79.089** |

Its folds under the first rule are identical to those of the paper, row by row. On the same signs, cuts at the nearest boundary
add 2.14 to 2.35 points (paired standard error 0.18 or less), and the numerical bound of the reconstruction, which uses other
grids and one multiplier for each cell, adds 0.79 to 1.01 points (paired standard error 0.11 or less). The two sets of signs
differ by at most 0.13 points. Refining the grids of the paper further, with six times as many points for the means and four times
as many multipliers, gives 78.760 per cent on its own signs (`check_grids.py`). Both programs bound the same minimum from below,
so both rules are valid.

## Standard errors

Standard errors are standard deviations across group means divided by the square root of the number of groups (64 for the main
comparison, 16 elsewhere). Paired standard errors use the 64 differences within groups. Column SE of Table 2 is the largest
standard error among the six shifts shown in a row. `out/table2.csv` has the standard error at every shift. For the adaptive rule
the largest values among the shifts shown are

| Setting | Largest standard error (points) | At shift |
|---|---|---|
| Complete nominations | 0.336 | 0.15 |
| 256 hidden by hub order | 0.393 | 0.2 |
| 640 hidden by hub order | 0.044 | 0.25 |
| 640 hidden, rows known | 0.336 | 0.225 |
| 256 hidden uniformly | 0.643 | 0.25 |

## Data

The edge list is not included. Download `facebook_combined.txt.gz` from the Stanford Network Analysis Project and run `python
prepare_edges.py facebook_combined.txt.gz`. `design/` identifies rows only by the vertex numbers of that public file and contains
no edges. `roots_school_intervals.py` needs the student file of ICPSR 37070, version 2. It checks every published count, inverts
the formula of Section S9 and compares the limits with Section 7.1. It writes no records.

## Results

`out/` holds one row per group of replicates. `exp_main.py power` also writes the statistics of every assignment to `statistics/`
(not included, 17 MB).

## Seeds

Nominations 9817, ties in the hub order 707, uniform deletion orders `[2026, group]`, fold order 11, other fold orders in Table
S15 101 to 120, denser lists 4111, varying responses 77 (S13) and 78 (S14). Replicates use `[8101, group]` for the main comparison
and the splits, `[8201, group]` for the changed coefficient, `[8301, group]` for the source of the prediction, `[8401, slots,
group]` for denser lists, `[8501, group]` for the schedules with target zero, `[8601, ...]` for the audit and 8801 for the prior.

## Environment

Python 3.10.12, numpy 2.2.6, scipy 1.15.3, numba 0.68.1, pandas 2.3.3. The cutoff 40 enters as log 40 <= 3.68888. The adaptive
rule is computed in double precision, with the lower bound of Section S8.4 in place of the exact minimum.
