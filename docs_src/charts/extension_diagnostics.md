## Description

The diagnostics the paper's theory points to, by year and frequency:

- **Left:** the share of the 20 seeds in which Lasso keeps no predictor. This is
  the real-data counterpart of Table 1's zero counts, averaged within each year.
- **Right:** Ridge's cross-validated penalty divided by the standard deviation of
  its training target, which is the penalty the fit applies. It is a median
  across seeds and within each year, on a log scale. The paper's Theorem 3 says
  it should fall as signals strengthen.

This is Figure C4 of the report. The monthly dip in the 1990s is where
cross-validation picks the smallest lambda on `glmnet`'s default path.
