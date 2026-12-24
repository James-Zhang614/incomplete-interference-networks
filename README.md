# Finite-Sample Inference with Incomplete Interference Networks

Wencheng Zhang · UC San Diego · Working paper, 2026

[Paper](manuscript.pdf) · [Online supplement](supplement.pdf)

How precisely can an experiment identify an average effect when some participants respond to treatment assignments missing from the observed network? This paper bounds confidence interval length and detectable effects while keeping those participants in the target population. A school experiment illustrates how assumptions about interference affect the conclusions.

## Numerical checks

[Code and results](checks/) for the non-audit columns of Table 1. These independently implemented checks cover selected results only.

## Network and audit reproduction

[Run the experiments](reproduction/) · [Power comparisons](reproduction/results/power.svg) · [Results](reproduction/results/) · [Checks](reproduction/results/verification.csv)

This AI-assisted reconstruction includes network preparation, exact sign counts, randomized audits, deletion experiments and an adaptive power sensitivity analysis. At an effect of 0.15 the exact benchmarks reproduce 20.029% and 87.039% power. The adaptive estimates are 79.089% and 76.764% under two block splits, compared with 75.885% in Table 2. The [reproduction guide](reproduction/README.md) documents this discrepancy and the remaining gaps.
