# Dataframe: `gonzalorrd/shen_xiu_2024:extension_results_G` - Extension: Ridge vs. Lasso by Frequency (Results)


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
Rows: 16
Columns: 21
$ freq                              <str> 'monthly', 'monthly', 'monthly', 'monthly', 'quarterly'
$ months                            <i64> 1, 1, 1, 1, 3
$ model                             <str> 'ridge', 'lasso', 'ols', 'ridge_minus_lasso', 'ridge'
$ n_forecasts                       <i64> 732, 732, 732, 732, 244
$ first_forecast           <datetime[ns]> 1965-01-31 00:00:00, 1965-01-31 00:00:00, 1965-01-31 00:00:00, null, 1965-03-31 00:00:00
$ last_forecast            <datetime[ns]> 2025-12-31 00:00:00, 2025-12-31 00:00:00, 2025-12-31 00:00:00, null, 2025-12-31 00:00:00
$ n_train_first                     <f64> 204.0, 204.0, 204.0, null, 68.0
$ p_over_n_first                    <f64> 0.06862745098039216, 0.06862745098039216, 0.06862745098039216, null, 0.20588235294117646
$ p_over_n_mean                     <f64> 0.0291745881861144, 0.0291745881861144, 0.0291745881861144, null, 0.08774459980440774
$ r2oos                             <f64> -0.014329276775891908, -0.031137639236131, -0.052287541718512465, 0.017810816688220044, -0.039202084332160325
$ r2oos_seed_min                    <f64> -0.022014841401108765, -0.04015332026448415, -0.0522875417185127, 0.00874730785041944, -0.0627055052961745
$ r2oos_seed_max                    <f64> -0.00861536905861282, -0.02086838273264613, -0.05228754171851224, 0.0210586113839033, -0.01765225870303988
$ r2oos_boot_lo                     <f64> -0.05170805048265228, -0.0767874311034275, -0.11612503249207452, 0.007512067849908105, -0.15566325858040056
$ r2oos_boot_hi                     <f64> 0.020803009298312553, 0.00974850425063939, 0.00970040205709588, 0.028643652962721013, 0.0559432024495993
$ cw_stat                           <f64> 1.321774575634849, 0.895537975107017, 1.8535835002803638, null, 2.160227463208312
$ cw_pvalue                         <f64> 0.0931242329961161, 0.18533716016540064, 0.0318993849724693, null, 0.0153995945940656
$ cw_share_reject                   <f64> 0.0, 0.0, 1.0, null, 1.0
$ share_seeds_ridge_better          <f64> null, null, null, 1.0, null
$ dm_stat                           <f64> null, null, null, 2.25474434798197, null
$ dm_pvalue                         <f64> null, null, null, 0.012229117610639705, null
$ dm_share_reject                   <f64> null, null, null, 0.75, null


```



## Provenance



What this is, where it is, what made it and from what, as `index.json` records it.

| | |
|--------------------------------|--------------------------------------------------------------------------------------|
| What                           | Dataframe `gonzalorrd/shen_xiu_2024:extension_results_G`, of pipeline `gonzalorrd/shen_xiu_2024`     |
| Where                          | `./_output/extension_results_G.parquet`                                                                 |
| Content                        | `sha256:c8efd05c504e5dfa0bc8ca71cc3e5860bf598661857eec48297e7c06122c98a7` · 14,694 bytes · 16 rows · 21 columns                                                               |
| Built by                       | `doit` in `gonzalorrd/shen_xiu_2024`                                 |
| Series                         | 21 columns documented                                             |



**Used by:** `gonzalorrd/shen_xiu_2024:chart/extension_r2_by_frequency`



## Dataframe Manifest

| Dataframe Name                 | Extension: Ridge vs. Lasso by Frequency (Results)                                                          |
|--------------------------------|--------------------------------------------------------------------------------------|
| Dataframe ID                   | [extension_results_G](../gonzalorrd--shen_xiu_2024/extension_results_G.md)                                       |
| Sources                        | Amit Goyal, Welch-Goyal predictor data (updated to 2025)                                          |
| Providers                      | Amit Goyal                                        |
| Provider Links                 | https://sites.google.com/view/agoyal145                                   |
| Tags                           | Equity Premium, Return Predictability, Ridge, Lasso, Extension                                             |
| Access Types                   | Public                                      |
| How is data pulled?            | Computed by src/run_extension.py from the Panel G predictor panels                                                   |
| Dataframe Path                 | `./_output/extension_results_G.parquet`                                                        |


**Linked Charts:**


- [gonzalorrd/shen_xiu_2024:chart/extension_r2_by_frequency](../../charts/gonzalorrd--shen_xiu_2024.extension_r2_by_frequency.md)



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

