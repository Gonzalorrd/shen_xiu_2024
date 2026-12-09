# Dataframe: `gonzalorrd/shen_xiu_2024:table_c2` - Table C2: The Finance 1 Row Three Ways


```{raw} html
<p class="cb-freshness">Data updated <time class="cb-relative-time" datetime="2026-12-09T04:02:32+00:00" title="2026-12-09 04:02 UTC">2026-12-09</time></p>
```


## Description

The update of our Finance 1 row of Table 2 through the last year in Panel R (Appendix C.4-C.5). `src/run_update.py` writes the forecasts, their R² and Figure C2's cumulative gains. The R² and the gains are committed, so it runs only on request: `doit -a run_update`, after `doit -a run_finance1:R`, both with access to WRDS. `src/finance1_exhibits.py update` (doit task `update_exhibits:table_c2`) writes Table C2 from committed R² alone, and `src/finance1_exhibits.py figure_c2` (`update_exhibits:figure_c2`) draws Figure C2 from the committed gains.

**Update forecasts** (`finance1_update_forecasts.parquet`): Panel R only, with the replication's models, grids and seeds. Each model forecasts every year from 1965 to the last year in the panel, which follows `END_DATE` (2025): 61 forecasts per model and seed, with training windows of 17 to 77 years. The 1965-2021 forecasts are the replication's, taken from `finance1_forecasts_R.parquet`, so only the later years are computed; `src/test_run_update.py` checks that the result equals a full run. Never committed, because the realized premium is built from CRSP's index level: `doit -a run_update` writes it to `_output/`, and computes the R² and the gains below from it.

**R² by seed** (`finance1_update_r2oos.csv`): out-of-sample R² over 1965 to the last year, against the prevailing-mean benchmark, in percent. One row per model and seed, committed under `data_manual/` with the last year in `end_year`, so Table C2 says which years its third column covers without the forecasts.

**Cumulative gain** (`finance1_update_cumulative_gain.csv`): the lines of Figure C2. For each model under its median seed (as in Figure B1), the running sum from 1965 of the benchmark's squared forecast errors minus the model's, as a percent of the benchmark's total over 1965 to the last year, so each line ends at that seed's R². Committed under `data_manual/`: like the R², it is an aggregate of forecast errors, the numbers the figure plots, and the realized premium cannot be recovered from it.

**Table C2** (`table_c2.csv`): the Finance 1 row three ways, each our median R² across seeds, next to the paper's:

- on Goyal's data (Panel G) over 1965-2021: the replication;
- on our rebuilt data (Panel R) over 1965-2021: the effect of rebuilding the data;
- on Panel R over 1965 to the last year: the update.

`table_c2.tex` is the same table for the report, and `update_verdict.txt` says whether the B.6(3) signs and rankings still hold over 1965 to the last year.

## Data Dictionary

Update forecasts (`finance1_update_forecasts.parquet`): the columns of the replication's forecasts (`finance1_forecasts_R.parquet`), with `panel` always R and `date` running to the last year.

R² by seed (`finance1_update_r2oos.csv`):

- **panel**: `str` R.
- **model**: `str` Ridge, Lasso, OLS, RF, GBRT, NN_l2 or NN_l1.
- **seed**: `int64` 0-49; 0 for OLS, which runs once.
- **r2oos**: `float64` Out-of-sample R² over 1965 to the last year, in percent.
- **end_year**: `int64` That last year (2025), the same in every row.

Cumulative gain (`finance1_update_cumulative_gain.csv`), one row per model and year:

- **panel**: `str` R.
- **model**: `str` Model name, as above.
- **seed**: `int64` The model's median seed, whose line Figure C2 draws; 0 for OLS.
- **year**: `int64` Forecast year, 1965 to the last year.
- **cumulative_gain**: `float64` Gain over the prevailing mean through that year, in percent of the benchmark's total squared error; in the last year, the seed's R².

Table C2 (`table_c2.csv`), one row per model in the paper's order:

- **model**: `str` Model name, as above.
- **Paper**: `float64` The paper's R² (Table 2, Finance 1 row).
- **Goyal (G), 1965-2021**: `float64` Our median R² on Panel G.
- **Rebuilt (R), 1965-2021**: `float64` Our median R² on Panel R over the paper's sample.
- **Rebuilt (R), 1965-2025**: `float64` Our median R² on Panel R through the last year; the column's name ends in that year.



## DataFrame Glimpse

```text
Rows: 7
Columns: 5
$ model                  <str> 'Ridge', 'Lasso', 'OLS', 'RF', 'GBRT'
$ Paper                  <f64> 0.8, -12.19, -81.08, 1.3, -14.21
$ Goyal (G), 1965-2021   <f64> 0.279994885175633, -16.628304547278262, -81.63003783075374, 0.7292333935619455, -14.596447493990295
$ Rebuilt (R), 1965-2021 <f64> 0.7101023645979754, -15.75344126314532, -110.68107403055728, -4.325689971931956, -13.545922093410478
$ Rebuilt (R), 1965-2025 <f64> 0.3601536926464477, -13.09532349214123, -103.43014890782705, -5.84403471922872, -14.47855595475992


```



## Provenance



What this is, where it is, what made it and from what, as `index.json` records it.

| | |
|--------------------------------|--------------------------------------------------------------------------------------|
| What                           | Dataframe `gonzalorrd/shen_xiu_2024:table_c2`, of pipeline `gonzalorrd/shen_xiu_2024`     |
| Where                          | `./_output/table_c2.csv`                                                                 |
| Content                        | `sha256:deece85a02949608f57023732c3a431efbb8a31d6544f66ac4d324e95c22befd` · 574 bytes · 7 rows · 5 columns                                                               |
| Built by                       | `doit` in `gonzalorrd/shen_xiu_2024`                                 |
| Series                         | 2 columns documented                                             |





## Dataframe Manifest

| Dataframe Name                 | Table C2: The Finance 1 Row Three Ways                                                          |
|--------------------------------|--------------------------------------------------------------------------------------|
| Dataframe ID                   | [table_c2](../gonzalorrd--shen_xiu_2024/table_c2.md)                                       |
| Sources                        | Derived from Finance 1 Panels G and R                                          |
| Providers                      | This project (finance1_exhibits.py)                                        |
| Provider Links                 | https://github.com/Gonzalorrd/shen_xiu_2024                                   |
| Tags                           | Equity Premium, Return Predictability, Machine Learning, Update                                             |
| Access Types                   | Derived                                      |
| How is data pulled?            | Computed by src/finance1_exhibits.py from finance1_r2oos_G.csv, finance1_r2oos_R.csv and finance1_update_r2oos.csv                                                   |
| Dataframe Path                 | `./_output/table_c2.csv`                                                        |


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

