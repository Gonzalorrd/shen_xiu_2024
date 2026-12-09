# Dataframe: `gonzalorrd/shen_xiu_2024:finance1_nn_centred` - Finance 1 Rule 4: Networks on a Centred Lambda Grid


```{raw} html
<p class="cb-freshness">Data updated <time class="cb-relative-time" datetime="2026-12-08T16:15:15+00:00" title="2026-12-08 16:15 UTC">2026-12-08</time></p>
```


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



## DataFrame Glimpse

```text
Rows: 100
Columns: 9
$ panel        <str> 'G', 'G', 'G', 'G', 'G'
$ model        <str> 'NN_l1', 'NN_l1', 'NN_l1', 'NN_l1', 'NN_l1'
$ seed         <i64> 0, 1, 2, 3, 4
$ r2oos        <f64> -10.136863961364263, -0.5203241101384926, -46.59832752791435, -3.120479302632595, -11.24968999278735
$ grid_low     <f64> -3.5, -3.5, -3.5, -3.5, -3.5
$ grid_high    <f64> -0.5, -0.5, -0.5, -0.5, -0.5
$ grid_points  <i64> 7, 7, 7, 7, 7
$ at_low_edge  <f64> 0.05263157894736842, 0.0701754385964912, 0.0350877192982456, 0.087719298245614, 0.0701754385964912
$ at_high_edge <f64> 0.15789473684210525, 0.0350877192982456, 0.087719298245614, 0.10526315789473684, 0.14035087719298245


```



## Provenance



What this is, where it is, what made it and from what, as `index.json` records it.

| | |
|--------------------------------|--------------------------------------------------------------------------------------|
| What                           | Dataframe `gonzalorrd/shen_xiu_2024:finance1_nn_centred`, of pipeline `gonzalorrd/shen_xiu_2024`     |
| Where                          | `./data_manual/finance1_nn_centred.csv`                                                                 |
| Content                        | `sha256:70b0db21b5fed98d97d33791c78b4a3ae204c27e1c5d4fb57f4da2af1e3f95bf` · 8,314 bytes · 100 rows · 9 columns                                                               |
| Built by                       | `doit` in `gonzalorrd/shen_xiu_2024`                                 |
| Series                         | 9 columns documented                                             |





## Dataframe Manifest

| Dataframe Name                 | Finance 1 Rule 4: Networks on a Centred Lambda Grid                                                          |
|--------------------------------|--------------------------------------------------------------------------------------|
| Dataframe ID                   | [finance1_nn_centred](../gonzalorrd--shen_xiu_2024/finance1_nn_centred.md)                                       |
| Sources                        | Derived from Finance 1 Panels G and R                                          |
| Providers                      | This project (run_finance1_rules.py)                                        |
| Provider Links                 | https://github.com/Gonzalorrd/shen_xiu_2024                                   |
| Tags                           | Equity Premium, Return Predictability, Machine Learning, Replication                                             |
| Access Types                   | Derived                                      |
| How is data pulled?            | Computed by src/run_finance1_rules.py (doit -a run_finance1_rules)                                                   |
| Dataframe Path                 | `./data_manual/finance1_nn_centred.csv`                                                        |


**Linked Charts:**

- None


## Pipeline Manifest

| Pipeline Name                   | shen_xiu_2024                       |
|---------------------------------|--------------------------------------------------------|
| Pipeline ID                     | [gonzalorrd/shen_xiu_2024](../../../index.md)              |
| Maintainer                      | Fernando Perez-Millan, Emilio Diaz, Alexander Cruz, Gonzalo Romero               |
| Contributors                    | Fernando Perez-Millan, Emilio Diaz, Alexander Cruz, Gonzalo Romero |
| Repository                     | https://github.com/Gonzalorrd/shen_xiu_2024                  |
| OS Compatibility                | Windows, Linux, macOS |
| Linked Dataframes               |  [gonzalorrd/shen_xiu_2024:extension_diagnostics_G](../../dataframes/gonzalorrd--shen_xiu_2024/extension_diagnostics_G.md)<br>  [gonzalorrd/shen_xiu_2024:extension_results_G](../../dataframes/gonzalorrd--shen_xiu_2024/extension_results_G.md)<br>  [gonzalorrd/shen_xiu_2024:finance1_forecasts_G](../../dataframes/gonzalorrd--shen_xiu_2024/finance1_forecasts_G.md)<br>  [gonzalorrd/shen_xiu_2024:finance1_nn_centred](../../dataframes/gonzalorrd--shen_xiu_2024/finance1_nn_centred.md)<br>  [gonzalorrd/shen_xiu_2024:finance1_nn_wide_grid](../../dataframes/gonzalorrd--shen_xiu_2024/finance1_nn_wide_grid.md)<br>  [gonzalorrd/shen_xiu_2024:finance1_panel_G](../../dataframes/gonzalorrd--shen_xiu_2024/finance1_panel_G.md)<br>  [gonzalorrd/shen_xiu_2024:finance1_r2oos](../../dataframes/gonzalorrd--shen_xiu_2024/finance1_r2oos.md)<br>  [gonzalorrd/shen_xiu_2024:finance1_r2oos_robustness](../../dataframes/gonzalorrd--shen_xiu_2024/finance1_r2oos_robustness.md)<br>  [gonzalorrd/shen_xiu_2024:finance1_rf_cv_trees](../../dataframes/gonzalorrd--shen_xiu_2024/finance1_rf_cv_trees.md)<br>  [gonzalorrd/shen_xiu_2024:finance1_update_cumulative_gain](../../dataframes/gonzalorrd--shen_xiu_2024/finance1_update_cumulative_gain.md)<br>  [gonzalorrd/shen_xiu_2024:finance1_update_r2oos](../../dataframes/gonzalorrd--shen_xiu_2024/finance1_update_r2oos.md)<br>  [gonzalorrd/shen_xiu_2024:panel_G_annual](../../dataframes/gonzalorrd--shen_xiu_2024/panel_G_annual.md)<br>  [gonzalorrd/shen_xiu_2024:panel_G_monthly](../../dataframes/gonzalorrd--shen_xiu_2024/panel_G_monthly.md)<br>  [gonzalorrd/shen_xiu_2024:panel_G_quarterly](../../dataframes/gonzalorrd--shen_xiu_2024/panel_G_quarterly.md)<br>  [gonzalorrd/shen_xiu_2024:panel_G_semiannual](../../dataframes/gonzalorrd--shen_xiu_2024/panel_G_semiannual.md)<br>  [gonzalorrd/shen_xiu_2024:table_b1](../../dataframes/gonzalorrd--shen_xiu_2024/table_b1.md)<br>  [gonzalorrd/shen_xiu_2024:table_b1_robustness](../../dataframes/gonzalorrd--shen_xiu_2024/table_b1_robustness.md)<br>  [gonzalorrd/shen_xiu_2024:table_C1](../../dataframes/gonzalorrd--shen_xiu_2024/table_C1.md)<br>  [gonzalorrd/shen_xiu_2024:table_c2](../../dataframes/gonzalorrd--shen_xiu_2024/table_c2.md)<br>  |


**Build Commands:**
```
doit
```

