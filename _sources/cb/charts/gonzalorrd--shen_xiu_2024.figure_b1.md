---
date: "2026-12-08 23:02:27"
tags: "Derived from Finance 1 Panel G"
category: "Equity Premium, Return Predictability, Machine Learning, Replication"
---

# Chart: Figure B1: Cumulative Gain over the Prevailing Mean (Finance 1)
For each Finance 1 model on Panel G, the running sum of the benchmark's squared forecast errors minus the model's, as a percent of the benchmark's total, 1965-2021; each line ends at the model's R2oos. Shrinkage methods are drawn next to their sparse counterparts.


```{raw} html
<p class="cb-freshness">Chart updated <time class="cb-relative-time" datetime="2026-12-09T04:02:27+00:00" title="2026-12-09 04:02 UTC">2026-12-09</time> · Data updated <time class="cb-relative-time" datetime="2026-12-08T16:15:15+00:00" title="2026-12-08 16:15 UTC">2026-12-08</time></p>
```


## Chart
```{raw} html
<iframe src="../../_static/gonzalorrd--shen_xiu_2024/figure_b1.html" height="500px" width="100%"></iframe>

<p style="text-align: center;">Sources: Derived from Finance 1 Panel G</p>
```
[Full Screen Chart](../download_chart/gonzalorrd--shen_xiu_2024/figure_b1.html)





**Description:** The Welch-Goyal cumulative diagnostic for our Finance 1 replication on Panel G. Each line is the running sum, from 1965, of the prevailing-mean benchmark's squared forecast error minus the model's, divided by the benchmark's total over 1965-2021 and shown in percent. A rising line means the model beat the benchmark that year; each line ends exactly at the model's out-of-sample R² in Table B1. A stochastic model is shown under its median seed.

**Layout:** Each shrinkage method (blue) sits next to its sparse counterpart (orange): Ridge vs Lasso, random forest vs gradient boosting, NN(ℓ2) vs NN(ℓ1). These three panels share one vertical scale. OLS/Ridgeless has its own panel and scale because its losses are an order of magnitude larger.

**What does this add that other charts might not?** With only 57 forecasts, one R² number can hinge on a few years. The paths show *when* each model gains or loses against the benchmark, and whether the shrinkage method's edge over its sparse counterpart is steady or comes from a handful of episodes.

**Formulas Used:** gain(t) = 100 × Σ_{s ≤ t} [(y_s − benchmark_s)² − (y_s − ŷ_s)²] / Σ_{s=1965}^{2021} (y_s − benchmark_s)².




## Provenance



What this is, where it is, what made it and from what, as `index.json` records it.

| | |
|--------------------------------|--------------------------------------------------------------------------------------|
| What                           | Chart `gonzalorrd/shen_xiu_2024:chart/figure_b1`, of pipeline `gonzalorrd/shen_xiu_2024`     |
| Where                          | `./_output/figure_b1.html`                                                                 |
| Content                        | `sha256:555b2db8969a4d2d089219b510387172f3cd8d6c494d27d87b5fbab4ad587b44` · 22,690 bytes                                                               |
| Built by                       | `doit` in `gonzalorrd/shen_xiu_2024`                                 |


**Made from:**

- `gonzalorrd/shen_xiu_2024:finance1_forecasts_G`: now at `sha256:b72cef465b1a…`





## Chart Specs

| Chart Name             | Figure B1: Cumulative Gain over the Prevailing Mean (Finance 1)                                                   |
|------------------------|------------------------------------------------------------|
| Chart ID               | figure_b1                                               |
| Tags                   | Equity Premium, Return Predictability, Machine Learning, Replication                                      |
| Data Series Start Date | 1965                                             |
| Data Frequency         | Annual                                              |
| Observation Period     | Year end                                     |
| Lag in Data Release    | N/A                                            |
| Data Release Timing    | N/A                                         |
| Seasonal Adjustment    | None                                    |
| Units                  | Percent of the benchmark's total squared error                                                  |
| HTML Chart             | [HTML](../download_chart/gonzalorrd--shen_xiu_2024/figure_b1.html)    |


## Dataframe Manifest

| Dataframe Name                 | Finance 1 Out-of-Sample Forecasts on Panel G (Table 2 replication)                                                          |
|--------------------------------|--------------------------------------------------------------------------------------|
| Dataframe ID                   | [finance1_forecasts_G](../dataframes/gonzalorrd--shen_xiu_2024/finance1_forecasts_G.md)                                       |
| Sources                        | Derived from Finance 1 Panel G                                          |
| Providers                      | This project (run_finance1.py)                                        |
| Provider Links                 | https://github.com/Gonzalorrd/shen_xiu_2024                                   |
| Tags                           | Equity Premium, Return Predictability, Machine Learning, Replication                                             |
| Access Types                   | Derived                                      |
| How is data pulled?            | Computed by src/run_finance1.py (doit -a run_finance1:G)                                                   |
| Dataframe Path                 | `./data_manual/finance1_forecasts_G.parquet`                                                        |


**Linked Charts:**


- [gonzalorrd/shen_xiu_2024:chart/figure_b1](../charts/gonzalorrd--shen_xiu_2024.figure_b1.md)



## Pipeline Manifest

| Pipeline Name                   | shen_xiu_2024                       |
|---------------------------------|--------------------------------------------------------|
| Pipeline ID                     | [gonzalorrd/shen_xiu_2024](../../index.md)              |
| Maintainer                      | Fernando Perez-Millan, Emilio Diaz, Alexander Cruz, Gonzalo Romero               |
| Contributors                    | Fernando Perez-Millan, Emilio Diaz, Alexander Cruz, Gonzalo Romero |
| Repository                     | https://github.com/Gonzalorrd/shen_xiu_2024                  |
| OS Compatibility                | Windows, Linux, macOS |
| Linked Dataframes               |  [gonzalorrd/shen_xiu_2024:extension_diagnostics_G](../dataframes/gonzalorrd--shen_xiu_2024/extension_diagnostics_G.md)<br>  [gonzalorrd/shen_xiu_2024:extension_results_G](../dataframes/gonzalorrd--shen_xiu_2024/extension_results_G.md)<br>  [gonzalorrd/shen_xiu_2024:finance1_forecasts_G](../dataframes/gonzalorrd--shen_xiu_2024/finance1_forecasts_G.md)<br>  [gonzalorrd/shen_xiu_2024:finance1_nn_centred](../dataframes/gonzalorrd--shen_xiu_2024/finance1_nn_centred.md)<br>  [gonzalorrd/shen_xiu_2024:finance1_nn_wide_grid](../dataframes/gonzalorrd--shen_xiu_2024/finance1_nn_wide_grid.md)<br>  [gonzalorrd/shen_xiu_2024:finance1_panel_G](../dataframes/gonzalorrd--shen_xiu_2024/finance1_panel_G.md)<br>  [gonzalorrd/shen_xiu_2024:finance1_r2oos](../dataframes/gonzalorrd--shen_xiu_2024/finance1_r2oos.md)<br>  [gonzalorrd/shen_xiu_2024:finance1_r2oos_robustness](../dataframes/gonzalorrd--shen_xiu_2024/finance1_r2oos_robustness.md)<br>  [gonzalorrd/shen_xiu_2024:finance1_rf_cv_trees](../dataframes/gonzalorrd--shen_xiu_2024/finance1_rf_cv_trees.md)<br>  [gonzalorrd/shen_xiu_2024:finance1_update_cumulative_gain](../dataframes/gonzalorrd--shen_xiu_2024/finance1_update_cumulative_gain.md)<br>  [gonzalorrd/shen_xiu_2024:finance1_update_r2oos](../dataframes/gonzalorrd--shen_xiu_2024/finance1_update_r2oos.md)<br>  [gonzalorrd/shen_xiu_2024:panel_G_annual](../dataframes/gonzalorrd--shen_xiu_2024/panel_G_annual.md)<br>  [gonzalorrd/shen_xiu_2024:panel_G_monthly](../dataframes/gonzalorrd--shen_xiu_2024/panel_G_monthly.md)<br>  [gonzalorrd/shen_xiu_2024:panel_G_quarterly](../dataframes/gonzalorrd--shen_xiu_2024/panel_G_quarterly.md)<br>  [gonzalorrd/shen_xiu_2024:panel_G_semiannual](../dataframes/gonzalorrd--shen_xiu_2024/panel_G_semiannual.md)<br>  [gonzalorrd/shen_xiu_2024:table_b1](../dataframes/gonzalorrd--shen_xiu_2024/table_b1.md)<br>  [gonzalorrd/shen_xiu_2024:table_b1_robustness](../dataframes/gonzalorrd--shen_xiu_2024/table_b1_robustness.md)<br>  [gonzalorrd/shen_xiu_2024:table_C1](../dataframes/gonzalorrd--shen_xiu_2024/table_C1.md)<br>  [gonzalorrd/shen_xiu_2024:table_c2](../dataframes/gonzalorrd--shen_xiu_2024/table_c2.md)<br>  |


**Build Commands:**
```
doit
```
