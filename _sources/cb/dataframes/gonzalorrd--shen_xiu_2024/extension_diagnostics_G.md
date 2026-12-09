# Dataframe: `gonzalorrd/shen_xiu_2024:extension_diagnostics_G` - Extension: Ridge vs. Lasso by Frequency (Diagnostics)


```{raw} html
<p class="cb-freshness">Data updated <time class="cb-relative-time" datetime="2026-12-08T05:57:48+00:00" title="2026-12-08 05:57 UTC">2026-12-08</time></p>
```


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



## DataFrame Glimpse

```text
Rows: 1159
Columns: 9
$ freq                  <str> 'monthly', 'monthly', 'monthly', 'monthly', 'monthly'
$ date         <datetime[ns]> 1965-01-31 00:00:00, 1965-02-28 00:00:00, 1965-03-31 00:00:00, 1965-04-30 00:00:00, 1965-05-31 00:00:00
$ lasso_nsel            <f64> 2.0, 2.0, 2.0, 2.0, 2.0
$ lasso_empty           <f64> 0.05, 0.15, 0.25, 0.2, 0.1
$ ridge_lambda          <f64> 0.16969384238096746, 0.15602792037887223, 0.1974925890712052, 0.20202096611561862, 0.18549376332715387
$ lasso_lambda          <f64> 0.005057592800060633, 0.00487698943722135, 0.005363206755383496, 0.005486181609628608, 0.005282928913268758
$ ridge_floor           <f64> 0.0, 0.0, 0.0, 0.0, 0.0
$ n_train               <i64> 204, 205, 206, 207, 208
$ months                <i64> 1, 1, 1, 1, 1


```



## Provenance



What this is, where it is, what made it and from what, as `index.json` records it.

| | |
|--------------------------------|--------------------------------------------------------------------------------------|
| What                           | Dataframe `gonzalorrd/shen_xiu_2024:extension_diagnostics_G`, of pipeline `gonzalorrd/shen_xiu_2024`     |
| Where                          | `./_output/extension_diagnostics_G.parquet`                                                                 |
| Content                        | `sha256:52ee0e46984fb69c6ce98189e7b5c596b35e0a56862737c4929a53c7a713037b` · 41,930 bytes · 1,159 rows · 9 columns                                                               |
| Built by                       | `doit` in `gonzalorrd/shen_xiu_2024`                                 |
| Series                         | 8 columns documented                                             |



**Used by:** `gonzalorrd/shen_xiu_2024:chart/extension_diagnostics`



## Dataframe Manifest

| Dataframe Name                 | Extension: Ridge vs. Lasso by Frequency (Diagnostics)                                                          |
|--------------------------------|--------------------------------------------------------------------------------------|
| Dataframe ID                   | [extension_diagnostics_G](../gonzalorrd--shen_xiu_2024/extension_diagnostics_G.md)                                       |
| Sources                        | Amit Goyal, Welch-Goyal predictor data (updated to 2025)                                          |
| Providers                      | Amit Goyal                                        |
| Provider Links                 | https://sites.google.com/view/agoyal145                                   |
| Tags                           | Equity Premium, Return Predictability, Ridge, Lasso, Extension                                             |
| Access Types                   | Public                                      |
| How is data pulled?            | Computed by src/run_extension.py from the Panel G predictor panels                                                   |
| Data available up to (min)     | 2025-12-31 00:00:00                                                             |
| Data available up to (max)     | 2025-12-31 00:00:00                                                             |
| Dataframe Path                 | `./_output/extension_diagnostics_G.parquet`                                                        |


**Linked Charts:**


- [gonzalorrd/shen_xiu_2024:chart/extension_diagnostics](../../charts/gonzalorrd--shen_xiu_2024.extension_diagnostics.md)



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

