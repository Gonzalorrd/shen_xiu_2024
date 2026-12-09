# Dataframe: `gonzalorrd/shen_xiu_2024:table_C1` - Table C1: Reconciliation of Panel R with Goyal


```{raw} html
<p class="cb-freshness">Data updated <time class="cb-relative-time" datetime="2026-12-08T04:31:35+00:00" title="2026-12-08 04:31 UTC">2026-12-08</time></p>
```


## Description

The data-validation exhibits of Appendix C.3, built by `src/validate_data.py` (doit task `validate_data`) from Panels G and R.

**Table C1** reconciles each series of Panel R (rebuilt from CRSP, FRED and Shiller) with Goyal's version (Panel G). Each rebuilt series is held to the pre-registered correlation threshold for its source: 0.99 for Shiller, FRED and CRSP-index series, 0.97 for series built from stock-level or daily data (ntis, svar), and 0.95 for proxies (lty, ltr, tms, ik). The thresholds are read from `src/test_data_validation.py`, where they were frozen, so the table and the tests always agree. A failure is reported as a finding, not tuned away. The ik proxy fails, and the table says so. b/m, eqis and dfr are taken from Goyal in both panels (Appendix C.2), so they are listed without a test.

The caption, including every number in it, is generated with the table (`_output/table_C1.tex`).

**Figure C1 data** holds the monthly values behind Figure C1, in long format.

## Data Dictionary

Table C1 (`table_C1.parquet`):

- **series**: `str` Goyal code of the series.
- **frequency**: `str` monthly, or annual for series Goyal posts only annually (ik, eqis).
- **source**: `str` Primary source of the rebuilt series, or "Goyal, in both panels (not rebuilt)".
- **class**: `str` Threshold class: primary, constructed or proxy.
- **threshold**: `float64` Pre-registered minimum correlation.
- **n**: `Int64` Number of common observations.
- **corr**: `float64` Correlation of Panel R with Panel G.
- **mean_abs_gap**: `float64` Mean absolute difference, in the series' units (logs for d/p, d/y, e/p, d/e; decimals otherwise).
- **max_abs_gap**: `float64` Largest absolute difference.
- **date_max_gap**: `datetime64[ns]` Date of the largest difference (empty when the series are identical).
- **result**: `str` PASS, FAIL, or "from Goyal".

Figure C1 data (`figure_C1_data.parquet`):

- **date**: `datetime64[ns]` Month end.
- **series**: `str` d/p, ntis, svar or dfy.
- **panel_R**: `float64` Rebuilt value.
- **panel_G**: `float64` Goyal's value.
- **difference**: `float64` panel_R - panel_G.



## DataFrame Glimpse

```text
Rows: 18
Columns: 11
$ series                <str> 'd/p', 'd/y', 'e/p', 'd/e', 'tbl'
$ frequency             <str> 'monthly', 'monthly', 'monthly', 'monthly', 'monthly'
$ source                <str> 'Shiller D12, CRSP price', 'Shiller D12, CRSP price', 'Shiller E12, CRSP price', 'Shiller D12 and E12', 'FRED TB3MS'
$ class                 <str> 'primary', 'primary', 'primary', 'primary', 'primary'
$ threshold             <f64> 0.99, 0.99, 0.99, 0.99, 0.99
$ n                     <i64> 948, 948, 948, 948, 948
$ corr                  <f64> 0.9999977309876406, 0.9999977301970664, 0.999990670756012, 0.999986921680503, 1.0
$ mean_abs_gap          <f64> 0.000141391984322602, 0.000141396316143331, 0.00016151338080366536, 0.00020817682387028321, 0.0
$ max_abs_gap           <f64> 0.02403127484586598, 0.0240236397209066, 0.04420031604203967, 0.033829202493623534, 0.0
$ date_max_gap <datetime[ns]> 2017-11-30 00:00:00, 2017-12-31 00:00:00, 2025-12-31 00:00:00, 2025-12-31 00:00:00, null
$ result                <str> 'PASS', 'PASS', 'PASS', 'PASS', 'PASS'


```



## Provenance



What this is, where it is, what made it and from what, as `index.json` records it.

| | |
|--------------------------------|--------------------------------------------------------------------------------------|
| What                           | Dataframe `gonzalorrd/shen_xiu_2024:table_C1`, of pipeline `gonzalorrd/shen_xiu_2024`     |
| Where                          | `./_data/table_C1.parquet`                                                                 |
| Content                        | `sha256:c6b55d930407772b4446de30491c8ca8b7a7b53bcb1d2d1552d2eb1bac8a440d` · 7,737 bytes · 18 rows · 11 columns                                                               |
| Built by                       | `doit` in `gonzalorrd/shen_xiu_2024`                                 |
| Series                         | 11 columns documented                                             |





## Dataframe Manifest

| Dataframe Name                 | Table C1: Reconciliation of Panel R with Goyal                                                          |
|--------------------------------|--------------------------------------------------------------------------------------|
| Dataframe ID                   | [table_C1](../gonzalorrd--shen_xiu_2024/table_C1.md)                                       |
| Sources                        | CRSP (WRDS), FRED, Robert Shiller, ie_data.xls, Amit Goyal                                          |
| Providers                      | Wharton Research Data Services, Federal Reserve Bank of St. Louis, Robert Shiller, Amit Goyal                                        |
| Provider Links                 | https://wrds-www.wharton.upenn.edu/, https://fred.stlouisfed.org/, https://shillerdata.com/, https://sites.google.com/view/agoyal145                                   |
| Tags                           | Data Validation, Welch-Goyal                                             |
| Access Types                   | WRDS subscription,Public,Public,Public                                      |
| How is data pulled?            | Computed by src/validate_data.py from Panels G and R                                                   |
| Dataframe Path                 | `./_data/table_C1.parquet`                                                        |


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

