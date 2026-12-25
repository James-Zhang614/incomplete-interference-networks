# Finite-Sample Inference with Incomplete Interference Networks

Wencheng Zhang · UC San Diego · Working paper, 2026

[Manuscript](manuscript.pdf) · [Supplement](supplement.pdf) · [LaTeX source](latex-source.zip) · [Replication package](replication-code.zip)

How precisely can a randomised experiment identify an average effect when some outcomes respond to assignments missing from the recorded network? The paper bounds confidence interval length and detectable effects while retaining those outcomes in the target. It also studies the consequences of missed reports and shared reporting failures.

## Reproduce the revised paper

[Replication guide](replication-code/README.md) · [Table 2](replication-code/out/table2.csv) · [Fold assignments](replication-code/design/folds.csv) · [Split sensitivity](replication-code/out/split_seeds.csv)

The main simulation uses a fixed friendship graph with simulated nominations and outcomes. With complete nominations and an absolute effect of 0.15, the adaptive procedure has 75.885% power, compared with 20.029% for the optimised range procedure. In Table S15, changing the order of the intact blocks across twenty additional seeds gives 75.684% to 78.961% power.

Run the following from the repository root with NumPy and pandas installed to rebuild the numerical tables and figure coordinates from saved group results.

```sh
cd replication-code
python make_tables.py
```

The [guide](replication-code/README.md) lists the dependencies, public graph input and simulation commands. The package covers selected results. It includes the Roots school interval script. It omits the Michigan household analysis script, the shared-team code for Table 3, individual records and raw network edges. See Sections S6 and S7.5 of the supplement for the household and shared-team calculations.

## Additional checks

[Table 1 checks](checks/) · [Earlier reconstruction](reproduction/) · [Comparison of implementations](replication-code/out/reconstruction.csv)

The earlier AI-assisted reconstruction is retained for comparison. Its two adaptive estimates, 76.764% and 79.089%, use different simulation settings from the paper. The [comparison script](replication-code/compare_reconstruction.py) varies the fold rule, assignment stream and numerical grids to recover all three estimates.
