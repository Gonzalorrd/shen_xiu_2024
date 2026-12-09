# Dataframe: `gonzalorrd/shen_xiu_2024:finance1_update_cumulative_gain` - Finance 1 Update: Cumulative Gain over the Prevailing Mean (Figure C2's lines)


```{raw} html
<p class="cb-freshness">Data updated <time class="cb-relative-time" datetime="2026-12-08T16:15:15+00:00" title="2026-12-08 16:15 UTC">2026-12-08</time></p>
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
Rows: 427
Columns: 5
$ panel           <str> 'R', 'R', 'R', 'R', 'R'
$ model           <str> 'Ridge', 'Ridge', 'Ridge', 'Ridge', 'Ridge'
$ seed            <i64> 39, 39, 39, 39, 39
$ year            <i64> 1965, 1966, 1967, 1968, 1969
$ cumulative_gain <f64> -0.2380905990979923, 2.05651024760478, 1.4203941787796732, 1.40505104194949, 3.752531261712536


```



## Provenance



What this is, where it is, what made it and from what, as `index.json` records it.

| | |
|--------------------------------|--------------------------------------------------------------------------------------|
| What                           | Dataframe `gonzalorrd/shen_xiu_2024:finance1_update_cumulative_gain`, of pipeline `gonzalorrd/shen_xiu_2024`     |
| Where                          | `./data_manual/finance1_update_cumulative_gain.csv`                                                                 |
| Content                        | `sha256:df62e3619899d5d31522f08f9a829c6a5a58300bb37d0acc08c8ecb49338a41c` · 15,028 bytes · 427 rows · 5 columns                                                               |
| Built by                       | `doit` in `gonzalorrd/shen_xiu_2024`                                 |
| Series                         | 5 columns documented                                             |



**Used by:** `gonzalorrd/shen_xiu_2024:chart/figure_c2`



## Dataframe Manifest

| Dataframe Name                 | Finance 1 Update: Cumulative Gain over the Prevailing Mean (Figure C2's lines)                                                          |
|--------------------------------|--------------------------------------------------------------------------------------|
| Dataframe ID                   | [finance1_update_cumulative_gain](../gonzalorrd--shen_xiu_2024/finance1_update_cumulative_gain.md)                                       |
| Sources                        | Derived from Finance 1 Panel R                                          |
| Providers                      | This project (run_update.py)                                        |
| Provider Links                 | https://github.com/Gonzalorrd/shen_xiu_2024                                   |
| Tags                           | Equity Premium, Return Predictability, Machine Learning, Update                                             |
| Access Types                   | Derived                                      |
| How is data pulled?            | Computed by src/run_update.py (doit -a run_update, after doit -a run_finance1:R)                                                   |
| Dataframe Path                 | `./data_manual/finance1_update_cumulative_gain.csv`                                                        |


**Linked Charts:**


- [gonzalorrd/shen_xiu_2024:chart/figure_c2](../../charts/gonzalorrd--shen_xiu_2024.figure_c2.md)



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

