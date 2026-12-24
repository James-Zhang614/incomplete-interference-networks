# Independent numerical checks for Table 1

This AI-assisted implementation was written after the paper from Section 6.2 and the online supplement. It checks the five non-audit columns for all nine designs. The original research code and the randomized audit experiment are outside this directory's scope.

## Run from the repository root

```sh
python -m pip install numpy
python checks/table1.py
```

Tested with Python 3.12 and NumPy 2.3.5. No external data are required. The script prints a CSV and raises an error if a computed entry differs from the manuscript at the displayed precision. See [saved output](table1.csv).

## Calculation

Condition on the first assignment sign, enumerate the binomial count of the other positive clean signs and integrate over both values of the first sign. Invert the product tests by 42 bisections. Reflection supplies the upper endpoint in expectation. For the two shifted alternatives, symmetry supplies the opposite tail. The expected entries at the end of the script are used only to check the rounded output.

At n = 1,024 and b = 32, the naive interval misses zero 17.03% of the time. The mean trimmed interval length is 0.161 and its power is 62.74%. All 45 values match at the reported precision. This check does not cover the empirical applications or other tables.
