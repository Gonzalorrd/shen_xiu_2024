# Dataframe: `gonzalorrd/shen_xiu_2024:panel_G_quarterly` - Predictor Panel G, Quarterly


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
Rows: 316
Columns: 24
$ d/p                         <f64> -3.047823860332477, -2.996389951972962, -2.951079109805718, -2.902206215543168, -2.875888292077585
$ d/y                         <f64> -3.056356895370426, -2.9937566390622012, -2.9576754397922715, -2.889710163429426, -2.890371757896165
$ e/p                         <f64> -2.48030289288994, -2.3573099926832923, -2.2771018453534926, -2.251618649402018, -2.1768759920652414
$ d/e                         <f64> -0.567520967442536, -0.6390799592896695, -0.673977264452225, -0.6505875661411495, -0.6990123000123434
$ svar                        <f64> 0.005887147491, 0.006811225346, 0.00418734428, 0.002452802964, 0.004886523072
$ b/m                         <f64> 0.7415349887133184, 0.7411167512690355, 0.740323398501324, 0.7253256789578274, 0.8414221218961625
$ ntis                        <f64> 0.031019969316856726, 0.0264727425275828, 0.02405854763688903, 0.02592159286584231, 0.02718703272745483
$ tbl                         <f64> 0.0038, 0.0038, 0.008, 0.0095, 0.01
$ lty                         <f64> 0.0213, 0.0216, 0.0213, 0.0243, 0.0241
$ ltr                         <f64> 0.0035017374799999335, 0.0005873777900000654, 0.00998744546800001, -0.039831736096, 0.010031671280000154
$ tms                         <f64> 0.0175, 0.0178, 0.0133, 0.0148, 0.0141
$ dfy                         <f64> 0.006, 0.0066, 0.006200000000000004, 0.0066, 0.006999999999999996
$ dfr                         <f64> 0.004205214194999973, 0.0038182238099997434, -0.028134649447999927, 0.022581708943999912, 0.00785024635999987
$ infl                        <f64> 0.018604651162790642, 0.004566210045662267, 0.0454545454545454, 0.017391304347825987, 0.0
$ ret                         <f64> -0.0016878172462388985, 0.011292943875120143, 0.0055001301269499425, 0.033445636973910675, -0.001243142907938588
$ retx                        <f64> -0.012358748058426294, -0.0024940131443812463, -0.00569830448511155, 0.014226731341154375, -0.014339666686238428
$ rf                          <f64> 0.0009500000000000064, 0.0009500000000000064, 0.0009500000000000064, 0.0020000000000000018, 0.002375000000000016
$ rf_comp                     <f64> 0.000900270026999772, 0.000900270026999772, 0.0012004500539997132, 0.00200132028799982, 0.0023017504409996725
$ eq_prem                     <f64> -0.002637817246238905, 0.010342943875120136, 0.004550130126949936, 0.03144563697391067, -0.003618142907938604
$ eq_prem_log                 <f64> -0.002638792250097224, 0.010280105584460335, 0.004535510610139637, 0.030900495197466248, -0.003616100396122886
$ eq_prem_rfcomp              <f64> -0.00258808727323867, 0.01039267384812037, 0.00429968007295023, 0.031444316685910856, -0.00354489334893826
$ eq_prem_log_rfcomp          <f64> -0.0025891082415027216, 0.010329789593054839, 0.004285329555764558, 0.030899177545639922, -0.0035430217224496074
$ infl_pit                    <f64> 0.00938967136150226, 0.018604651162790642, 0.027397260273972712, 0.026666666666666616, 0.017316017316017174
$ date               <datetime[ns]> 1947-03-31 00:00:00, 1947-06-30 00:00:00, 1947-09-30 00:00:00, 1947-12-31 00:00:00, 1948-03-31 00:00:00


```



## Provenance



What this is, where it is, what made it and from what, as `index.json` records it.

| | |
|--------------------------------|--------------------------------------------------------------------------------------|
| What                           | Dataframe `gonzalorrd/shen_xiu_2024:panel_G_quarterly`, of pipeline `gonzalorrd/shen_xiu_2024`     |
| Where                          | `./_data/panel_G_quarterly.parquet`                                                                 |
| Content                        | `sha256:f7d72186cbe4f5d24b24526b41fac56c6091b3f0bff481a68294d808c4be3489` · 79,162 bytes · 316 rows · 24 columns                                                               |
| Built by                       | `doit` in `gonzalorrd/shen_xiu_2024`                                 |
| Series                         | 18 columns documented                                             |





## Dataframe Manifest

| Dataframe Name                 | Predictor Panel G, Quarterly                                                          |
|--------------------------------|--------------------------------------------------------------------------------------|
| Dataframe ID                   | [panel_G_quarterly](../gonzalorrd--shen_xiu_2024/panel_G_quarterly.md)                                       |
| Sources                        | Amit Goyal, Welch-Goyal predictor data (updated to 2025)                                          |
| Providers                      | Amit Goyal                                        |
| Provider Links                 | https://sites.google.com/view/agoyal145                                   |
| Tags                           | Equity Premium, Return Predictability, Welch-Goyal                                             |
| Access Types                   | Public                                      |
| How is data pulled?            | Web download via Python                                                   |
| Data available up to (min)     | 2025-12-31 00:00:00                                                             |
| Data available up to (max)     | 2025-12-31 00:00:00                                                             |
| Dataframe Path                 | `./_data/panel_G_quarterly.parquet`                                                        |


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

