## Description

The diagnostics behind the two Finance 1 rules fixed before their results were seen, rules 3 and 4. The report's Appendix C states each rule and its outcome. Written by `src/run_finance1_rules.py` and read by `src/finance1_numbers.py`. The three files are committed under `data_manual/`, so the doit task `run_finance1_rules` does nothing while they exist; `doit -a run_finance1_rules` reruns it (about 50 minutes, and it needs Panel R, so WRDS). They hold R² and λ choices only, no forecasts. R² is in percent, as in Table B1.

**Rule 3, trees in the forest's cross-validation** (`finance1_rf_cv_trees.csv`): the random forest on Panel G with seeds 0-9, with each cross-validation candidate scored by 50 trees (the main specification) and by 500.

**Rule 4, the networks' λ grid** (`finance1_nn_wide_grid.csv`): the λ that cross-validation picks for each network in each forecast window, on a wider grid than Table B2's: log λ from -5 to 2 in steps of 0.5, instead of [-2, 1]. Both panels, seeds 0-19.

**Rule 4's robustness run** (`finance1_nn_centred.csv`): a network gets one if, on either panel, at least 10% of its choices on the wider grid fall below Table B2's range. Its grid has Table B2's width and number of points, moved in steps of 0.5 so that its centre is the median choice, and it runs under 50 seeds.

## Data Dictionary

Rule 3 (`finance1_rf_cv_trees.csv`):

- **panel**: `str` G.
- **model**: `str` RF.
- **cv_trees**: `int64` Trees that score each cross-validation candidate: 50 or 500.
- **seed**: `int64` 0-9.
- **r2oos**: `float64` Out-of-sample R², in percent.

Rule 4, wider grid (`finance1_nn_wide_grid.csv`), one row per forecast window:

- **panel**: `str` G or R.
- **model**: `str` NN_l2 or NN_l1.
- **seed**: `int64` 0-19.
- **n_train**: `int64` Training observations in the window, from 17 (the 1965 forecast) to 73.
- **log_lambda**: `float64` The log λ that cross-validation chose.

Rule 4, robustness run (`finance1_nn_centred.csv`), one row per network that rule 4 selects, panel and seed:

- **panel**, **model**, **seed**: as above, with seeds 0-49.
- **r2oos**: `float64` Out-of-sample R², in percent.
- **grid_low**, **grid_high**: `float64` Ends of the moved log λ grid.
- **grid_points**: `int64` Points in the grid, as many as Table B2's.
- **at_low_edge**, **at_high_edge**: `float64` Share of the forecast windows whose choice is at each end of the grid.
