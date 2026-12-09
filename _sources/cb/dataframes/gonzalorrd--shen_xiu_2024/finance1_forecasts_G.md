# Dataframe: `gonzalorrd/shen_xiu_2024:finance1_forecasts_G` - Finance 1 Out-of-Sample Forecasts on Panel G (Table 2 replication)


```{raw} html
<p class="cb-freshness">Data updated <time class="cb-relative-time" datetime="2026-12-08T16:15:15+00:00" title="2026-12-08 16:15 UTC">2026-12-08</time></p>
```



**Description:** Every out-of-sample forecast behind our Finance 1 row of Table 2 (Shen and Xiu, 2024). Each model is trained on an expanding window that starts in 1948 and forecasts the next year's log equity premium as Giannone, Lenza and Primiceri (2021) define it, the processing the paper's footnote 16 names: `log(Index_t + D12_t) - log(Index_{t-1}) - log(1 + Rfree_t)`, with the S&P 500 level, its 12-month dividends and the annual risk-free rate (`eq_prem_glp`). Forecasts run from 1965 to 2021: 57 forecasts per model and seed. Predictors are standardized with the training window's own mean and standard deviation.

**Files:** one per panel. `finance1_forecasts_G.parquet` (Goyal's posted data) is committed under `data_manual/`, so Figure B1 builds without rerunning the models. `finance1_forecasts_R.parquet` (our data, rebuilt from CRSP, FRED and Shiller) is never committed, because its realized premium is built from CRSP's index level: `doit -a run_finance1:R` writes it to `_output/`, with access to WRDS.

**Columns:** `panel` (G or R), `model`, `seed` (0-49 for the stochastic models; OLS runs once), `date` (the year being forecast), `y` (realized premium), `y_hat` (forecast), `benchmark` (prevailing mean of the premium up to the previous year), `n_train` (training observations), `lambda_` (the penalty that cross-validation chose in that window: glmnet's λ for Ridge and Lasso, as `penalized.fit_cv` picks it, and the weight λ on the ℓ2 or ℓ1 penalty for the two networks, from Table B2's grid of log λ in [-2, 1]; empty for OLS, RF and GBRT), `n_selected` (the number of non-zero coefficients: all 16 for OLS and Ridge, which set none to zero, and those Lasso keeps; empty for the other models).

**How it is built:** `src/run_finance1.py`, using the engine in `src/expanding_window.py` and the models in `src/models.py`. The out-of-sample R², in percent, is `100 * (1 - sum((y - y_hat)^2) / sum((y - benchmark)^2))`; every model's and seed's is in `finance1_r2oos_G.csv` and `finance1_r2oos_R.csv`.

**Robustness rows** (five other definitions of the premium) keep only their R², in `finance1_r2oos_robustness_G.csv` and `finance1_r2oos_robustness_R.csv`. The definitions are listed on that dataframe's page.



## DataFrame Glimpse

```text
Rows: 17157
Columns: 10
$ panel               <str> 'G', 'G', 'G', 'G', 'G'
$ model               <str> 'Ridge', 'Ridge', 'Ridge', 'Ridge', 'Ridge'
$ seed                <i64> 0, 0, 0, 0, 0
$ date       <datetime[ns]> 1965-12-31 00:00:00, 1966-12-31 00:00:00, 1967-12-31 00:00:00, 1968-12-31 00:00:00, 1969-12-31 00:00:00
$ y                   <f64> 0.0772101359494353, -0.15202727040785335, 0.17019045381633952, 0.0511545145446028, -0.1501233061064004
$ y_hat               <f64> 0.05071267133901418, 0.05031668473044183, 0.0525765557775285, -0.035276214545085754, 0.02417533094380528
$ benchmark           <f64> 0.12230752411995727, 0.11980211366603938, 0.10549530397793977, 0.10873006146985975, 0.10598836875913323
$ n_train             <i64> 17, 18, 19, 20, 21
$ lambda_             <f64> 0.654599175265505, 0.272012813419204, 0.362883125247998, 0.14092431821375162, 0.28392220102545024
$ n_selected          <f64> 16.0, 16.0, 16.0, 16.0, 16.0


```



## Provenance



What this is, where it is, what made it and from what, as `index.json` records it.

| | |
|--------------------------------|--------------------------------------------------------------------------------------|
| What                           | Dataframe `gonzalorrd/shen_xiu_2024:finance1_forecasts_G`, of pipeline `gonzalorrd/shen_xiu_2024`     |
| Where                          | `./data_manual/finance1_forecasts_G.parquet`                                                                 |
| Content                        | `sha256:b72cef465b1a4720e37a3d62e1015a5179adf98612dff89a9e09e9ba5c3a3607` · 168,774 bytes · 17,157 rows · 10 columns                                                               |
| Built by                       | `doit` in `gonzalorrd/shen_xiu_2024`                                 |
| Series                         | 9 columns documented                                             |



**Used by:** `gonzalorrd/shen_xiu_2024:chart/figure_b1`



## Dataframe Manifest

| Dataframe Name                 | Finance 1 Out-of-Sample Forecasts on Panel G (Table 2 replication)                                                          |
|--------------------------------|--------------------------------------------------------------------------------------|
| Dataframe ID                   | [finance1_forecasts_G](../gonzalorrd--shen_xiu_2024/finance1_forecasts_G.md)                                       |
| Sources                        | Derived from Finance 1 Panel G                                          |
| Providers                      | This project (run_finance1.py)                                        |
| Provider Links                 | https://github.com/Gonzalorrd/shen_xiu_2024                                   |
| Tags                           | Equity Premium, Return Predictability, Machine Learning, Replication                                             |
| Access Types                   | Derived                                      |
| How is data pulled?            | Computed by src/run_finance1.py (doit -a run_finance1:G)                                                   |
| Data available up to (min)     | 2021-12-31 00:00:00                                                             |
| Data available up to (max)     | 2021-12-31 00:00:00                                                             |
| Dataframe Path                 | `./data_manual/finance1_forecasts_G.parquet`                                                        |


**Linked Charts:**


- [gonzalorrd/shen_xiu_2024:chart/figure_b1](../../charts/gonzalorrd--shen_xiu_2024.figure_b1.md)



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

