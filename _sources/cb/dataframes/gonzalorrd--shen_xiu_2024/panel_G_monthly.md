# Dataframe: `gonzalorrd/shen_xiu_2024:panel_G_monthly` - Predictor Panel G, Monthly


```{raw} html
<p class="cb-freshness">Data updated <time class="cb-relative-time" datetime="2026-12-08T04:27:24+00:00" title="2026-12-08 04:27 UTC">2026-12-08</time></p>
```


## Description

These panels hold the Welch-Goyal predictors of the US equity premium, used by
the Shen and Xiu (2024) Finance 1 replication and by our frequency extension.
Panel G is built from Amit Goyal's posted workbook. Panel R, with the same
layout, is rebuilt from primary sources (CRSP, FRED, Shiller), except b/m, eqis
and dfr, which are copied from Panel G. lty, ltr and ik in Panel R are close
proxies, not exact rebuilds. Panel R files carry CRSP data and must not be
redistributed.

- `panel_G_{monthly, quarterly, semiannual, annual}`: 14 predictors plus targets.
  The coarser frequencies are aggregated from the monthly data with one set of
  rules (end-of-period values for prices, yields and ntis; compounding for
  returns and inflation; summing for svar). Applied to Goyal's Monthly sheet,
  these rules reproduce his Quarterly and Annual sheets.
- `finance1_panel_G`: annual, all 16 predictors, from Goyal's own Annual sheet.
  This is the input to the Table 2 replication. The Finance 1 panels also carry
  the Table 2 target, `eq_prem_glp`, and its variant with the other risk-free
  convention, `eq_prem_glp_rfcomp`.

Each row is a period-end date. Predictors are measured at the end of the period
and are not lagged. The target is the return earned during the period. To
forecast period t, use the predictors from row t-1. b/m, eqis and dfr are taken
from Goyal in both panels, because their primary inputs are commercial or
discontinued.

## Data Dictionary

- **date**: `datetime64[ns]` Period-end date (index).
- **d/p**: `float64` Log dividend-price ratio, log D12 - log P.
- **d/y**: `float64` Log dividend yield, log D12 - log P of the previous period.
- **e/p**: `float64` Log earnings-price ratio, log E12 - log P.
- **d/e**: `float64` Log payout ratio, log D12 - log E12.
- **svar**: `float64` Stock variance: sum of squared daily S&P 500 returns in the period.
- **b/m**: `float64` Dow Jones book-to-market ratio (from Goyal).
- **ntis**: `float64` Net equity expansion of NYSE stocks.
- **tbl**: `float64` 3-month T-bill yield, annualized, decimal.
- **lty**: `float64` Long-term government bond yield, annualized, decimal.
- **ltr**: `float64` Long-term government bond return over the period.
- **tms**: `float64` Term spread, lty - tbl.
- **dfy**: `float64` Default yield spread, BAA - AAA.
- **dfr**: `float64` Default return spread, corporate minus government bond return (from Goyal).
- **infl**: `float64` CPI inflation over the period, as Goyal posts it. It is not yet published at the period end.
- **infl_pit**: `float64` Point-in-time inflation: monthly CPI inflation lagged one month for its release, then compounded over the period. It is known at the period end, so use it for point-in-time forecasts.
- **eqis**: `float64` Percent equity issuing (Finance 1 panel only; from Goyal).
- **ik**: `float64` Investment-to-capital ratio (Finance 1 panel only).
- **ret**: `float64` S&P 500 total return over the period (CRSP value-weighted, with dividends).
- **retx**: `float64` S&P 500 return without dividends.
- **rf**: `float64` Risk-free return over the period, Goyal's convention (start-of-quarter T-bill yield times 3/12, compounded across quarters).
- **rf_comp**: `float64` Compounded monthly risk-free return.
- **eq_prem**: `float64` Equity premium, ret - rf. Appendix B.8 pre-registered this simple premium, but it misses the OLS anchor (R2oos -94.86 vs. the paper's -81.08), so it is not the target.
- **eq_prem_log**: `float64` Log equity premium, log(1 + ret) - log(1 + rf).
- **eq_prem_rfcomp**: `float64` ret - rf_comp.
- **eq_prem_log_rfcomp**: `float64` log(1 + ret) - log(1 + rf_comp): **the target y_t of the frequency panels** (`TARGET`). It is the log S&P 500 return minus the log compounded 1-month T-bill return (Appendix C.2), and at k months it equals the sum of the k monthly values, which the extension needs.
- **eq_prem_glp**: `float64` (Finance 1 panels only) log(Index_t + D12_t) - log(Index_{t-1}) - log(1 + rf_t): **the Table 2 target** (`FINANCE1_TARGET`). It is the annual premium as Giannone, Lenza and Primiceri's replication code builds it, which the paper's footnote 16 points to. On their copy of Goyal's file it reproduces their target to 8e-16, and on Panel G it gives the OLS anchor R2oos -81.63 (paper: -81.08). It adds 12-month dividends, so it does not add up across months.
- **eq_prem_glp_rfcomp**: `float64` (Finance 1 panels only) The same with rf_comp (`FINANCE1_TARGET_RFCOMP`), for the robustness row with the other annual risk-free convention.



## DataFrame Glimpse

```text
Rows: 948
Columns: 24
$ d/p                         <f64> -3.088916617486835, -3.0694576477874365, -3.047823860332477, -2.98980610942991, -2.96283039093113
$ d/y                         <f64> -3.065659755322568, -3.084253671975024, -3.0648177333471054, -3.0294751762098384, -2.9717867029532017
$ e/p                         <f64> -2.628892057838408, -2.553992109581115, -2.48030289288994, -2.396978683392618, -2.3462007786254
$ d/e                         <f64> -0.46002455964842753, -0.515465538206322, -0.567520967442536, -0.5928274260372917, -0.6166296123057293
$ svar                        <f64> 0.002111721471, 0.001364143447, 0.002411282573, 0.002307361465, 0.002545085348
$ b/m                         <f64> 0.680004433606739, 0.6858580212409167, 0.7415349887133184, 0.770042194092827, 0.7763663220088627
$ ntis                        <f64> 0.0315384591742185, 0.030102661969124363, 0.031019969316856726, 0.03134597062217942, 0.025894317539196875
$ tbl                         <f64> 0.0038, 0.0038, 0.0038, 0.0038, 0.0038
$ lty                         <f64> 0.0214, 0.0214, 0.0213, 0.0217, 0.0216
$ ltr                         <f64> -0.0006, 0.0021, 0.002, -0.0037, 0.0033
$ tms                         <f64> 0.0176, 0.0176, 0.0175, 0.0179, 0.0178
$ dfy                         <f64> 0.005600000000000004, 0.005700000000000004, 0.006, 0.0063000000000000035, 0.0064
$ dfr                         <f64> 0.0011, -0.0016, 0.0047, 0.0057, -0.0013
$ infl                        <f64> 0.0, 0.0, 0.018604651162790642, 0.0, 0.0
$ ret                         <f64> 0.022013, -0.008307, -0.015008, -0.03956, -0.00099
$ retx                        <f64> 0.020953, -0.015166, -0.017731, -0.040772, -0.01047
$ rf                          <f64> 0.0003, 0.0003, 0.0003, 0.0003, 0.0003
$ rf_comp                     <f64> 0.0003, 0.0003, 0.0003, 0.0003, 0.0003
$ eq_prem                     <f64> 0.021713, -0.008607, -0.015308, -0.03986, -0.00129
$ eq_prem_log                 <f64> 0.021474256848169983, -0.00864165041023357, -0.015421714679439534, -0.04066372119855908, -0.0012904453826713149
$ eq_prem_rfcomp              <f64> 0.021713, -0.008607, -0.015308, -0.03986, -0.00129
$ eq_prem_log_rfcomp          <f64> 0.021474256848169983, -0.00864165041023357, -0.015421714679439534, -0.04066372119855908, -0.0012904453826713149
$ infl_pit                    <f64> 0.00938967136150226, 0.0, 0.0, 0.018604651162790642, 0.0
$ date               <datetime[ns]> 1947-01-31 00:00:00, 1947-02-28 00:00:00, 1947-03-31 00:00:00, 1947-04-30 00:00:00, 1947-05-31 00:00:00


```



## Provenance



What this is, where it is, what made it and from what, as `index.json` records it.

| | |
|--------------------------------|--------------------------------------------------------------------------------------|
| What                           | Dataframe `gonzalorrd/shen_xiu_2024:panel_G_monthly`, of pipeline `gonzalorrd/shen_xiu_2024`     |
| Where                          | `./_data/panel_G_monthly.parquet`                                                                 |
| Content                        | `sha256:48c151c3eeefbea63eb92cae5fb4dabe7dff29d4c315a49de227e459a4e0717e` · 183,071 bytes · 948 rows · 24 columns                                                               |
| Built by                       | `doit` in `gonzalorrd/shen_xiu_2024`                                 |
| Series                         | 18 columns documented                                             |





## Dataframe Manifest

| Dataframe Name                 | Predictor Panel G, Monthly                                                          |
|--------------------------------|--------------------------------------------------------------------------------------|
| Dataframe ID                   | [panel_G_monthly](../gonzalorrd--shen_xiu_2024/panel_G_monthly.md)                                       |
| Sources                        | Amit Goyal, Welch-Goyal predictor data (updated to 2025)                                          |
| Providers                      | Amit Goyal                                        |
| Provider Links                 | https://sites.google.com/view/agoyal145                                   |
| Tags                           | Equity Premium, Return Predictability, Welch-Goyal                                             |
| Access Types                   | Public                                      |
| How is data pulled?            | Web download via Python                                                   |
| Data available up to (min)     | 2025-12-31 00:00:00                                                             |
| Data available up to (max)     | 2025-12-31 00:00:00                                                             |
| Dataframe Path                 | `./_data/panel_G_monthly.parquet`                                                        |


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

