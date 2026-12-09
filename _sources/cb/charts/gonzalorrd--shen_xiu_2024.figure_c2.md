---
date: "2026-12-08 23:02:30"
tags: "Derived from Finance 1 Panel R"
category: "Equity Premium, Return Predictability, Machine Learning, Update"
---

# Chart: Figure C2: Cumulative Gain over the Prevailing Mean, Updated through 2025
Figure B1 on our rebuilt Panel R through the latest year, with the years after the paper's sample (2022 onward) shaded; each line ends at the model's 1965-2025 R2oos. Drawn from the committed cumulative gains, so a clean clone builds it without the update's forecasts or WRDS.


```{raw} html
<p class="cb-freshness">Chart updated <time class="cb-relative-time" datetime="2026-12-09T04:02:30+00:00" title="2026-12-09 04:02 UTC">2026-12-09</time> · Data updated <time class="cb-relative-time" datetime="2026-12-08T16:15:15+00:00" title="2026-12-08 16:15 UTC">2026-12-08</time></p>
```


## Chart
```{raw} html
<iframe src="../../_static/gonzalorrd--shen_xiu_2024/figure_c2.html" height="500px" width="100%"></iframe>

<p style="text-align: center;">Sources: Derived from Finance 1 Panel R</p>
```
[Full Screen Chart](../download_chart/gonzalorrd--shen_xiu_2024/figure_c2.html)





**Description:** The update of our Finance 1 replication. Same design, models, grids and seeds as Figure B1, run on our rebuilt Panel R (CRSP, FRED and Shiller, with Goyal's b/m, eqis and dfr) through the last complete year, 2025. The shaded years (2022 onward) are new relative to the paper's sample. Each line ends at the model's 1965-2025 out-of-sample R², the third column of Table C2.

**How to read it:** A rising line means the model beat the prevailing-mean benchmark that year. Four new years are too few to judge on their own; what matters is whether the paper's signs and shrinkage-beats-selection rankings still hold over 1965-2025, which is the verdict reported with Table C2.

**What does this add that other charts might not?** It shows whether the post-2021 years move any model's cumulative record, and compares the rebuilt-data paths with the Goyal-data paths in Figure B1.

**Formulas Used:** Same as Figure B1, with the benchmark's total squared error taken over 1965-2025.

**Where it is built:** from committed files, like Table C2 and the verdict. `src/run_update.py` writes each line, a model's cumulative gain by year (`finance1_update_cumulative_gain.csv`), next to the update's R², so a clean clone draws this chart without the update's forecasts or WRDS. The forecasts are not committed, because their realized premium is built from CRSP's index level; the gains are aggregates of forecast errors, the numbers the chart plots.




## Provenance



What this is, where it is, what made it and from what, as `index.json` records it.

| | |
|--------------------------------|--------------------------------------------------------------------------------------|
| What                           | Chart `gonzalorrd/shen_xiu_2024:chart/figure_c2`, of pipeline `gonzalorrd/shen_xiu_2024`     |
| Where                          | `./_output/figure_c2.html`                                                                 |
| Content                        | `sha256:497ca704ef6799196e754be89966e120507dc6248cfbb32900ad41423863a9bc` · 23,914 bytes                                                               |
| Built by                       | `doit` in `gonzalorrd/shen_xiu_2024`                                 |


**Made from:**

- `gonzalorrd/shen_xiu_2024:finance1_update_cumulative_gain`: now at `sha256:df62e3619899…`





## Chart Specs

| Chart Name             | Figure C2: Cumulative Gain over the Prevailing Mean, Updated through 2025                                                   |
|------------------------|------------------------------------------------------------|
| Chart ID               | figure_c2                                               |
| Tags                   | Equity Premium, Return Predictability, Machine Learning, Update                                      |
| Data Series Start Date | 1965                                             |
| Data Frequency         | Annual                                              |
| Observation Period     | Year end                                     |
| Lag in Data Release    | N/A                                            |
| Data Release Timing    | N/A                                         |
| Seasonal Adjustment    | None                                    |
| Units                  | Percent of the benchmark's total squared error                                                  |
| HTML Chart             | [HTML](../download_chart/gonzalorrd--shen_xiu_2024/figure_c2.html)    |


## Dataframe Manifest

| Dataframe Name                 | Finance 1 Update: Cumulative Gain over the Prevailing Mean (Figure C2's lines)                                                          |
|--------------------------------|--------------------------------------------------------------------------------------|
| Dataframe ID                   | [finance1_update_cumulative_gain](../dataframes/gonzalorrd--shen_xiu_2024/finance1_update_cumulative_gain.md)                                       |
| Sources                        | Derived from Finance 1 Panel R                                          |
| Providers                      | This project (run_update.py)                                        |
| Provider Links                 | https://github.com/Gonzalorrd/shen_xiu_2024                                   |
| Tags                           | Equity Premium, Return Predictability, Machine Learning, Update                                             |
| Access Types                   | Derived                                      |
| How is data pulled?            | Computed by src/run_update.py (doit -a run_update, after doit -a run_finance1:R)                                                   |
| Dataframe Path                 | `./data_manual/finance1_update_cumulative_gain.csv`                                                        |


**Linked Charts:**


- [gonzalorrd/shen_xiu_2024:chart/figure_c2](../charts/gonzalorrd--shen_xiu_2024.figure_c2.md)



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
