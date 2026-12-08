## Description

Outputs of the extension: Ridge against Lasso on the US equity premium at
monthly, quarterly, semi-annual and annual frequency ($h = 1, 3, 6, 12$ months),
with one-step-ahead forecasts at each frequency, so returns never overlap. Built
by `src/run_extension.py` from the Panel G predictor panels. See the report's
Extension section for the results and the README for the pre-registered
hypotheses.

Each frequency is run under 20 random cross-validation seeds; the numbers below
are medians across seeds unless stated otherwise. R2 values are in decimals.

## extension_results_G

One row per frequency (`freq`, `months`) and `model`: `ridge`, `lasso`, `ols`, and
`ridge_minus_lasso` for the comparison.

- `r2oos`: out-of-sample R2 against the prevailing mean; `r2oos_seed_min`,
  `r2oos_seed_max`: its range across seeds; `r2oos_boot_lo`, `r2oos_boot_hi`: 90%
  moving-block bootstrap band of the median.
- `n_forecasts`, `first_forecast`, `last_forecast`; `n_train_first`: observations
  in the first training window; `p_over_n_first`, `p_over_n_mean`.
- Model rows: `cw_stat`, `cw_pvalue` (Clark-West against the benchmark, one-sided),
  `cw_share_reject` (share of seeds rejecting at 5%).
- `ridge_minus_lasso` rows: `dm_stat`, `dm_pvalue` (Diebold-Mariano with the
  Harvey-Leybourne-Newbold correction, one-sided, Ridge more accurate),
  `dm_share_reject`, and `share_seeds_ridge_better`.

## extension_diagnostics_G

One row per frequency and forecast `date`:

- `lasso_nsel`: predictors Lasso keeps (median across seeds); `lasso_empty`: share
  of seeds in which it keeps none, the real-data counterpart of the paper's
  Table 1 zero counts.
- `ridge_lambda`, `lasso_lambda`: cross-validated penalties in `glmnet`'s units
  (median across seeds). Ridge's effective penalty is `ridge_lambda` divided by
  the standard deviation of its training target.
- `ridge_floor`: share of seeds in which cross-validation chose the smallest
  lambda on `glmnet`'s default path, so the grid limited how little Ridge shrinks.
- `n_train`: observations in the training window.
