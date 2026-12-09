# Methodology

## Monte Carlo (Figure 5, Table 1)

Samples of $n = 500$ observations and $p = 300$ predictors are drawn from the
data-generating process of Section 3.1 of the paper, in three settings of signal
strength and sparsity, 1,000 times each. Ridge and Lasso are tuned by 10-fold
cross-validation on one fold partition shared by both. Each fit is scored by the
paper's relative prediction error against the zero predictor (equation 8).
Every random draw derives from one committed seed, so the results do not depend
on how many processes run them. The fits use R's `glmnet`, the package the paper
used, and the verdict is the `glmnet` run. Our Python implementation runs on the
same draws and folds and is reported next to it: the two agree on Lasso and differ
on how often Ridge picks the zero predictor, for reasons the report discusses
(Section 2.4).

## Finance 1 (Table 2) and the update

The annual equity premium, 1948 onward, is forecast one year ahead from the 16
predictors lagged one year:

- **Window:** expanding, with predictors standardized on each training window
  only, so no future information enters.
- **Benchmark:** the prevailing mean of past premia.
- **Metric:** the out-of-sample $R^2$ against that benchmark, over 1965--2021 for
  the replication and through 2025 for the update.
- **Models:** the paper's seven: Ridge, Lasso, OLS, random forest, gradient
  boosting, and neural networks with $\ell_2$ and $\ell_1$ penalties. Tuning
  follows the paper's grids, and the stochastic methods are run under many
  seeds, with medians reported.

## Extension: Ridge against Lasso across frequencies

The paper's evidence on the equity premium uses one frequency. The extension
reruns Ridge against Lasso at monthly, quarterly, semi-annual and annual
frequency ($h = 1, 3, 6, 12$ months), with **one-step-ahead forecasts** at each
frequency.

- **No overlapping returns.** Sampling every $h$ months means no two targets
  share a month, so forecast errors are not mechanically correlated. The paper's
  random 10-fold cross-validation and the standard forecast-comparison tests
  therefore apply as published, with no purging, embargo or long HAC lags.
- **A move along the theory's $p/n$ axis.** With 14 predictors, the first
  training window has 204, 68, 34 and 17 observations, so $p/n$ rises from 0.07
  to 0.82.
- **Same design throughout.** An expanding window from 1948 and forecasts from
  1965. Every model is refit and retuned at every origin, and inflation is lagged
  for its release, so forecasts use only published data.
- **Inference:**
  - Diebold--Mariano with the Harvey--Leybourne--Newbold correction, for Ridge
    against Lasso;
  - Clark--West, for each model against the benchmark;
  - moving-block bootstrap bands on every out-of-sample $R^2$;
  - medians across 20 cross-validation seeds.
- **Diagnostics from the theory:**
  - how often Lasso keeps no predictor, the real-data counterpart of Table 1's
    zero counts;
  - Ridge's cross-validated penalty, which the paper's Theorem 3 says falls as
    signals strengthen.

The hypotheses (H1, H2) and their decision rules were committed before any
extension result existed; the report states which held.
