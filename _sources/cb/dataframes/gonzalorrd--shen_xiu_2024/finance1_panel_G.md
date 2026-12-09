# Dataframe: `gonzalorrd/shen_xiu_2024:finance1_panel_G` - Finance 1 Panel G (annual, 16 predictors)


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
Rows: 79
Columns: 28
$ d/p                         <f64> -2.902206215543168, -2.793866120687066, -2.687966832647533, -2.630762576031109, -2.824834576982026
$ d/y                         <f64> -2.902206215543168, -2.8004235212332254, -2.5902671654458267, -2.433732694263292, -2.6724352724316764
$ e/p                         <f64> -2.251618649402018, -1.8927436102860824, -1.9774279093757183, -1.9722209246486389, -2.276426242066992
$ d/e                         <f64> -0.6505875661411495, -0.9011225104009837, -0.7105389232718146, -0.65854165138247, -0.5484083349150336
$ svar                        <f64> 0.019338520081, 0.022099810111, 0.012305915453000006, 0.02146130857, 0.012182239626000008
$ b/m                         <f64> 0.7253256789578274, 0.840947546531303, 0.796429283861959, 0.7225384419335655, 0.721316346618133
$ ntis                        <f64> 0.02592159286584231, 0.015014544847642721, 0.0271755819950914, 0.031359199992622835, 0.0361507866845071
$ tbl                         <f64> 0.0095, 0.0116, 0.011, 0.0134, 0.0173
$ lty                         <f64> 0.0243, 0.0237, 0.0209, 0.0224, 0.0269
$ ltr                         <f64> -0.02627466147588864, 0.03385014785511786, 0.0643905296981975, 0.0005048300127130645, -0.039421605282187966
$ tms                         <f64> 0.0148, 0.0121, 0.0099, 0.009, 0.0096
$ dfy                         <f64> 0.0066, 0.007399999999999997, 0.0072999999999999975, 0.0053, 0.006
$ dfr                         <f64> 0.00291082676165455, 0.007508639222166824, -0.0313029053835554, 0.020646982042910045, 0.012518514837358441
$ infl                        <f64> 0.08837209302325566, 0.02991452991453003, -0.020746887966805017, 0.05932203389830493, 0.06000000000000005
$ eqis                        <f64> 0.23962986598596042, 0.1571404484909796, 0.19186911254338126, 0.2270227808326787, 0.2648236661929983
$ ik                          <f64> 0.0346861982, 0.034959023, 0.029395513, 0.034493886, 0.0326824678
$ ret                         <f64> 0.0490908887698336, 0.0525817218190321, 0.18057448906670182, 0.32945820887233634, 0.23425051693482235
$ retx                        <f64> -0.0064997859419617665, -0.00840507873751228, 0.0977053133663328, 0.23029882876135033, 0.16019755165275074
$ rf                          <f64> 0.00485841377408991, 0.010138286149824483, 0.011474020020354692, 0.011726136592259406, 0.014629433518044133
$ rf_comp                     <f64> 0.005011295205620936, 0.00812988604764486, 0.011156624285101113, 0.012167285608502887, 0.014900682357239514
$ eq_prem                     <f64> 0.044232474995743676, 0.0424434356692076, 0.16910046904634712, 0.317732072280077, 0.21962108341677822
$ eq_prem_log                 <f64> 0.043077319141969, 0.0411586905329904, 0.15459248245419455, 0.27311357926260316, 0.1959404612796832
$ eq_prem_rfcomp              <f64> 0.04407959356421265, 0.04445183577138723, 0.1694178647816007, 0.31729092326383346, 0.21934983457758284
$ eq_prem_log_rfcomp          <f64> 0.042925188452956856, 0.04314891243985368, 0.154906326940584, 0.272677638300109, 0.195673159170009
$ eq_prem_glp                 <f64> 0.048601184673975034, 0.04274082527780942, 0.1520965923053396, 0.25491996427324515, 0.1955015960923299
$ eq_prem_glp_rfcomp          <f64> 0.04844905398496287, 0.0447310471846727, 0.152410436791729, 0.254484023310751, 0.19523429398265563
$ infl_pit                    <f64> 0.084507042253521, 0.04761904761904767, -0.01652892561983421, 0.037815126050420034, 0.06882591093117374
$ date               <datetime[ns]> 1947-12-31 00:00:00, 1948-12-31 00:00:00, 1949-12-31 00:00:00, 1950-12-31 00:00:00, 1951-12-31 00:00:00


```



## Provenance



What this is, where it is, what made it and from what, as `index.json` records it.

| | |
|--------------------------------|--------------------------------------------------------------------------------------|
| What                           | Dataframe `gonzalorrd/shen_xiu_2024:finance1_panel_G`, of pipeline `gonzalorrd/shen_xiu_2024`     |
| Where                          | `./_data/finance1_panel_G.parquet`                                                                 |
| Content                        | `sha256:33527278194035bc4d2df64f929b50c057b168d31d45bf8e815e050f2eabe797` · 35,784 bytes · 79 rows · 28 columns                                                               |
| Built by                       | `doit` in `gonzalorrd/shen_xiu_2024`                                 |
| Series                         | 22 columns documented                                             |





## Dataframe Manifest

| Dataframe Name                 | Finance 1 Panel G (annual, 16 predictors)                                                          |
|--------------------------------|--------------------------------------------------------------------------------------|
| Dataframe ID                   | [finance1_panel_G](../gonzalorrd--shen_xiu_2024/finance1_panel_G.md)                                       |
| Sources                        | Amit Goyal, Welch-Goyal predictor data (updated to 2025)                                          |
| Providers                      | Amit Goyal                                        |
| Provider Links                 | https://sites.google.com/view/agoyal145                                   |
| Tags                           | Equity Premium, Return Predictability, Welch-Goyal                                             |
| Access Types                   | Public                                      |
| How is data pulled?            | Web download via Python                                                   |
| Data available up to (min)     | 2025-12-31 00:00:00                                                             |
| Data available up to (max)     | 2025-12-31 00:00:00                                                             |
| Dataframe Path                 | `./_data/finance1_panel_G.parquet`                                                        |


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

