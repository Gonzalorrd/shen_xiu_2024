---
date: "2026-12-08 23:02:37"
tags: "Amit Goyal, Welch-Goyal predictor data (updated to 2025)"
category: "Equity Premium, Ridge, Lasso, Extension"
---

# Chart: Ridge vs. Lasso: Out-of-Sample R2 by Frequency
Out-of-sample R2 of Ridge and Lasso against the historical mean at h = 1, 3, 6 and 12 months, and the Ridge - Lasso gap, with 90% block-bootstrap bands (Figure C3).


```{raw} html
<p class="cb-freshness">Chart updated <time class="cb-relative-time" datetime="2026-12-09T04:02:37+00:00" title="2026-12-09 04:02 UTC">2026-12-09</time> · Data updated <time class="cb-relative-time" datetime="2026-12-08T05:57:48+00:00" title="2026-12-08 05:57 UTC">2026-12-08</time></p>
```


## Chart
```{raw} html
<iframe src="../../_static/gonzalorrd--shen_xiu_2024/extension_r2_by_frequency.html" height="500px" width="100%"></iframe>

<p style="text-align: center;">Sources: Amit Goyal, Welch-Goyal predictor data (updated to 2025)</p>
```
[Full Screen Chart](../download_chart/gonzalorrd--shen_xiu_2024/extension_r2_by_frequency.html)




## Description

Out-of-sample R2 of Ridge and Lasso against the historical mean of the equity
premium at $h = 1, 3, 6$ and $12$ months (left), and the gap between them in
percentage points (right). Points are medians across 20 cross-validation seeds,
and bars are 90% moving-block bootstrap bands. Moving to coarser frequencies
shrinks the training sample, so $p/n$ rises, which the hover labels show.

This is Figure C3 of the report, where the caption states the takeaway with the
numbers the pipeline produced.




## Provenance



What this is, where it is, what made it and from what, as `index.json` records it.

| | |
|--------------------------------|--------------------------------------------------------------------------------------|
| What                           | Chart `gonzalorrd/shen_xiu_2024:chart/extension_r2_by_frequency`, of pipeline `gonzalorrd/shen_xiu_2024`     |
| Where                          | `./_output/figure_c3_extension.html`                                                                 |
| Content                        | `sha256:a94574979c84a46073a028a451984beb13cb56df44eeab9b4e1a28644ae4a1e8` · 13,599 bytes                                                               |
| Built by                       | `doit` in `gonzalorrd/shen_xiu_2024`                                 |


**Made from:**

- `gonzalorrd/shen_xiu_2024:extension_results_G`: now at `sha256:c8efd05c504e…`





## Chart Specs

| Chart Name             | Ridge vs. Lasso: Out-of-Sample R2 by Frequency                                                   |
|------------------------|------------------------------------------------------------|
| Chart ID               | extension_r2_by_frequency                                               |
| Tags                   | Equity Premium, Ridge, Lasso, Extension                                      |
| Data Series Start Date | 1965-01-31                                             |
| Data Frequency         | Monthly, Quarterly, Semi-annual, Annual                                              |
| Observation Period     | Whole out-of-sample period (1965-2025): one value per frequency                                     |
| Lag in Data Release    | None (computed by the pipeline)                                            |
| Data Release Timing    | Recomputed with the pipeline                                         |
| Units                  | Percent (R2); percentage points (gap)                                                  |
| HTML Chart             | [HTML](../download_chart/gonzalorrd--shen_xiu_2024/extension_r2_by_frequency.html)    |


## Dataframe Manifest

| Dataframe Name                 | Extension: Ridge vs. Lasso by Frequency (Results)                                                          |
|--------------------------------|--------------------------------------------------------------------------------------|
| Dataframe ID                   | [extension_results_G](../dataframes/gonzalorrd--shen_xiu_2024/extension_results_G.md)                                       |
| Sources                        | Amit Goyal, Welch-Goyal predictor data (updated to 2025)                                          |
| Providers                      | Amit Goyal                                        |
| Provider Links                 | https://sites.google.com/view/agoyal145                                   |
| Tags                           | Equity Premium, Return Predictability, Ridge, Lasso, Extension                                             |
| Access Types                   | Public                                      |
| How is data pulled?            | Computed by src/run_extension.py from the Panel G predictor panels                                                   |
| Dataframe Path                 | `./_output/extension_results_G.parquet`                                                        |


**Linked Charts:**


- [gonzalorrd/shen_xiu_2024:chart/extension_r2_by_frequency](../charts/gonzalorrd--shen_xiu_2024.extension_r2_by_frequency.md)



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
