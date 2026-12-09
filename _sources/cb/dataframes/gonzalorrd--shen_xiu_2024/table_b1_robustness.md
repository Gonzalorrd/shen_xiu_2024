# Dataframe: `gonzalorrd/shen_xiu_2024:table_b1_robustness` - Table B1 Robustness: the Finance 1 Row under Other Premium Definitions


```{raw} html
<p class="cb-freshness">Data updated <time class="cb-relative-time" datetime="2026-12-09T04:02:24+00:00" title="2026-12-09 04:02 UTC">2026-12-09</time></p>
```


## Description

The Finance 1 results behind Table B1, computed from the forecasts in `finance1_forecasts_G.parquet` and `finance1_forecasts_R.parquet`. R² is out of sample, against the prevailing-mean benchmark, in percent: `100 * (1 - sum((y - y_hat)^2) / sum((y - benchmark)^2))` over the forecasts of 1965 to 2021.

**R² by seed** (`finance1_r2oos_G.csv` and `finance1_r2oos_R.csv`), written by `src/run_finance1.py`: one row per panel, model and seed. Every model except OLS runs under 50 seeds; OLS runs once. The pre-registered tests in `src/test_finance1.py` read these files.

**Committed, and rerun only on request.** These files, like the robustness rows, are committed under `data_manual/`, so a clean clone builds Table B1 without the runs (about 45 minutes per panel) and without WRDS. The doit tasks `run_finance1:G` and `run_finance1:R` do nothing while the files exist; `doit -a run_finance1:G` reruns Panel G, and `doit -a run_finance1:R` reruns Panel R, which needs WRDS. They hold R² only: the Panel R forecasts behind them are never committed (see `finance1_forecasts`).

**Robustness rows** (`finance1_r2oos_robustness_G.csv` and `finance1_r2oos_robustness_R.csv`), from the same tasks: the same R² under five other definitions of the premium, with 5 seeds:

- `eq_prem_glp_rfcomp`: the main target (GLP's premium) with the compounded monthly risk-free rate. It differs from the main target only in the risk-free convention.
- `eq_prem`, `eq_prem_rfcomp`, `eq_prem_log`, `eq_prem_log_rfcomp`: the simple or log premium built from CRSP's S&P 500 return, each with Goyal's risk-free rate or the compounded one.

**Table B1** (`table_b1.csv`), written by `src/finance1_exhibits.py` (doit task `finance1_exhibits`): our Finance 1 row of Table 2 next to the paper's. For each panel, the median R² across seeds (the number we report, Appendix B.6(2)) and the 5-95% band across seeds. `table_b1.tex` is the same table for the report.

**Table B1's robustness rows** (`table_b1_robustness.csv`), from the same task: each panel's median R² per model under each definition of the premium. Every column, the main target's included, uses the robustness rows' 5 seeds, so the columns differ only in the target. `table_b1_robustness.tex` is the same table for the report.

## Data Dictionary

R² by seed (`finance1_r2oos_G.csv`, `finance1_r2oos_R.csv`):

- **panel**: `str` G (Goyal's posted data) or R (rebuilt from CRSP, FRED and Shiller).
- **model**: `str` Ridge, Lasso, OLS, RF, GBRT, NN_l2 or NN_l1.
- **seed**: `int64` 0-49; 0 for OLS.
- **r2oos**: `float64` Out-of-sample R², in percent.

Robustness rows (`finance1_r2oos_robustness_G.csv`, `finance1_r2oos_robustness_R.csv`): the same four columns, with seeds 0-4, and

- **target**: `str` The definition of the premium, as listed above.

Table B1 (`table_b1.csv`), one row per model in the paper's order:

- **model**: `str` Model name, as above.
- **paper**: `float64` The paper's R² (Table 2, Finance 1 row).
- **G_median**, **R_median**: `float64` Median R² across seeds, on Panel G and on Panel R.
- **G_low**, **G_high**, **R_low**, **R_high**: `float64` 5th and 95th percentiles across seeds.
- **G_n_seeds**, **R_n_seeds**: `int64` Number of seeds: 50, or 1 for OLS.

Table B1's robustness rows (`table_b1_robustness.csv`), one row per panel and model:

- **panel**: `str` G or R.
- **model**: `str` Model name, as above.
- **eq_prem_glp**: `float64` Median R² under the main target, GLP's premium, on seeds 0-4.
- **eq_prem_glp_rfcomp**, **eq_prem**, **eq_prem_rfcomp**, **eq_prem_log**, **eq_prem_log_rfcomp**: `float64` Median R² under each of the other definitions, as listed above, on the same seeds.



## DataFrame Glimpse

```text
Rows: 14
Columns: 8
$ panel              <str> 'G', 'G', 'G', 'G', 'G'
$ model              <str> 'Ridge', 'Lasso', 'OLS', 'RF', 'GBRT'
$ eq_prem_glp        <f64> 0.3979782287997335, -18.642322925733936, -81.63003783075374, -1.702117544339199, -14.021309411222791
$ eq_prem_glp_rfcomp <f64> 0.4035505785523918, -18.863020072272143, -81.6210563694014, -0.9203178474022966, -9.30922874595423
$ eq_prem            <f64> 0.420892691027075, -16.2705761765313, -94.8552438799975, -1.1831816370428516, -9.73374912040197
$ eq_prem_rfcomp     <f64> 0.3676436201529354, -15.691953872424236, -94.9677525642126, -7.33651619125235, -14.23143875363091
$ eq_prem_log        <f64> 0.0001604065751448, -19.1925173248003, -82.69594878179976, -1.3877627315180607, -7.943736327561313
$ eq_prem_log_rfcomp <f64> -0.0776955283179337, -19.73220148400159, -82.6657730920025, 0.2509522391446195, -15.084204766180845


```



## Provenance



What this is, where it is, what made it and from what, as `index.json` records it.

| | |
|--------------------------------|--------------------------------------------------------------------------------------|
| What                           | Dataframe `gonzalorrd/shen_xiu_2024:table_b1_robustness`, of pipeline `gonzalorrd/shen_xiu_2024`     |
| Where                          | `./_output/table_b1_robustness.csv`                                                                 |
| Content                        | `sha256:f532c4f4d7c5dcf1b0e600cdbf419166e0f4ce67d0daca9b938a37725a7a1e5a` · 1,832 bytes · 14 rows · 8 columns                                                               |
| Built by                       | `doit` in `gonzalorrd/shen_xiu_2024`                                 |
| Series                         | 8 columns documented                                             |





## Dataframe Manifest

| Dataframe Name                 | Table B1 Robustness: the Finance 1 Row under Other Premium Definitions                                                          |
|--------------------------------|--------------------------------------------------------------------------------------|
| Dataframe ID                   | [table_b1_robustness](../gonzalorrd--shen_xiu_2024/table_b1_robustness.md)                                       |
| Sources                        | Derived from Finance 1 Panels G and R                                          |
| Providers                      | This project (finance1_exhibits.py)                                        |
| Provider Links                 | https://github.com/Gonzalorrd/shen_xiu_2024                                   |
| Tags                           | Equity Premium, Return Predictability, Machine Learning, Replication                                             |
| Access Types                   | Derived                                      |
| How is data pulled?            | Computed by src/finance1_exhibits.py from finance1_r2oos.csv and finance1_r2oos_robustness.csv                                                   |
| Dataframe Path                 | `./_output/table_b1_robustness.csv`                                                        |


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

