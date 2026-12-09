---
date: "2026-12-08 23:02:37"
tags: "Amit Goyal, Welch-Goyal predictor data (updated to 2025)"
category: "Equity Premium, Ridge, Lasso, Extension"
---

# Chart: Ridge vs. Lasso: Diagnostics Through Time
Share of seeds in which Lasso keeps no predictor, and Ridge's effective penalty (lambda-hat / sd of the training target), by year and frequency (Figure C4).


```{raw} html
<p class="cb-freshness">Chart updated <time class="cb-relative-time" datetime="2026-12-09T04:02:37+00:00" title="2026-12-09 04:02 UTC">2026-12-09</time> · Data updated <time class="cb-relative-time" datetime="2026-12-08T05:57:48+00:00" title="2026-12-08 05:57 UTC">2026-12-08</time></p>
```


## Chart
```{raw} html
<iframe src="../../_static/gonzalorrd--shen_xiu_2024/extension_diagnostics.html" height="500px" width="100%"></iframe>

<p style="text-align: center;">Sources: Amit Goyal, Welch-Goyal predictor data (updated to 2025)</p>
```
[Full Screen Chart](../download_chart/gonzalorrd--shen_xiu_2024/extension_diagnostics.html)




## Description

The diagnostics the paper's theory points to, by year and frequency:

- **Left:** the share of the 20 seeds in which Lasso keeps no predictor. This is
  the real-data counterpart of Table 1's zero counts, averaged within each year.
- **Right:** Ridge's cross-validated penalty divided by the standard deviation of
  its training target, which is the penalty the fit applies. It is a median
  across seeds and within each year, on a log scale. The paper's Theorem 3 says
  it should fall as signals strengthen.

This is Figure C4 of the report. The monthly dip in the 1990s is where
cross-validation picks the smallest lambda on `glmnet`'s default path.




## Provenance



What this is, where it is, what made it and from what, as `index.json` records it.

| | |
|--------------------------------|--------------------------------------------------------------------------------------|
| What                           | Chart `gonzalorrd/shen_xiu_2024:chart/extension_diagnostics`, of pipeline `gonzalorrd/shen_xiu_2024`     |
| Where                          | `./_output/figure_c4_extension.html`                                                                 |
| Content                        | `sha256:f0cd367e1d76a107d1fcb13391593ec91d6b001d898c36c984f45f389b88de2b` · 21,121 bytes                                                               |
| Built by                       | `doit` in `gonzalorrd/shen_xiu_2024`                                 |


**Made from:**

- `gonzalorrd/shen_xiu_2024:extension_diagnostics_G`: now at `sha256:52ee0e46984f…`





## Chart Specs

| Chart Name             | Ridge vs. Lasso: Diagnostics Through Time                                                   |
|------------------------|------------------------------------------------------------|
| Chart ID               | extension_diagnostics                                               |
| Tags                   | Equity Premium, Ridge, Lasso, Extension                                      |
| Data Series Start Date | 1965-01-31                                             |
| Data Frequency         | Annual averages of each frequency's forecasts                                              |
| Observation Period     | Calendar year                                     |
| Lag in Data Release    | None (computed by the pipeline)                                            |
| Data Release Timing    | Recomputed with the pipeline                                         |
| Units                  | Percent of seeds (left); penalty, log scale (right)                                                  |
| HTML Chart             | [HTML](../download_chart/gonzalorrd--shen_xiu_2024/extension_diagnostics.html)    |


## Dataframe Manifest

| Dataframe Name                 | Extension: Ridge vs. Lasso by Frequency (Diagnostics)                                                          |
|--------------------------------|--------------------------------------------------------------------------------------|
| Dataframe ID                   | [extension_diagnostics_G](../dataframes/gonzalorrd--shen_xiu_2024/extension_diagnostics_G.md)                                       |
| Sources                        | Amit Goyal, Welch-Goyal predictor data (updated to 2025)                                          |
| Providers                      | Amit Goyal                                        |
| Provider Links                 | https://sites.google.com/view/agoyal145                                   |
| Tags                           | Equity Premium, Return Predictability, Ridge, Lasso, Extension                                             |
| Access Types                   | Public                                      |
| How is data pulled?            | Computed by src/run_extension.py from the Panel G predictor panels                                                   |
| Dataframe Path                 | `./_output/extension_diagnostics_G.parquet`                                                        |


**Linked Charts:**


- [gonzalorrd/shen_xiu_2024:chart/extension_diagnostics](../charts/gonzalorrd--shen_xiu_2024.extension_diagnostics.md)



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
