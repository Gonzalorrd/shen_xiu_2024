# Data Sources

## Two panels from the same code

The equity-premium exercises use the 16 Welch--Goyal predictors. The pipeline
builds them twice, through the same aggregation and predictor code:

- **Panel G** from Amit Goyal's posted workbook, the input the paper used;
- **Panel R** rebuilt from primary sources, with Goyal's file as an independent
  second source. Reconciling the two is the data validation.

Panels are produced at monthly, quarterly, semi-annual and annual frequency
(listed under Dataframes on this site). Raw downloads stay
in `_data/` and are never committed.

## Sources

| Source | Access | What it provides |
|---|---|---|
| Goyal's predictor workbook ("Updated data (up to 2025)") | Public download, no credentials | Every input for Panel G: Monthly, Quarterly and Annual sheets |
| Robert Shiller, `ie_data.xls` ([shillerdata.com](https://shillerdata.com/)) | Public download | Trailing 12-month dividends and earnings, D12 and E12 (d/p, d/y, e/p, d/e) |
| FRED | Public, no API key | `TB3MS` (tbl), `AAA` and `BAA` (dfy), `LTGOVTBD` then `GS20` (lty), `CPIAUCNS` (infl), `PNFI` and `K1NTOTL1ES000` (ik) |
| CRSP, through WRDS | Licensed; needs a WRDS account | S&P 500 index level and returns (`msp500_v2`), daily returns for svar (`dsp500_v2`), the T-bill return (`mcti`, `tfz_mth_rf`), the 20-year Treasury index for ltr (`tfz_mth_ft`), and NYSE stocks for ntis (`msf_v2`) |

CRSP data are licensed: they must not be committed or redistributed, and
Panel R carries them. So the published site leaves out the Panel R data pages,
the Panel R forecasts and the interactive Figure C1, whose pages show the values
themselves; `doit` builds them on a machine with WRDS access. The aggregates
computed from Panel R (Table C1, the R² tables) are shown.

## What is rebuilt, and what is not

- **Rebuilt from primary sources:** the valuation ratios (d/p, d/y, e/p, d/e),
  svar, ntis, tbl, tms, dfy, infl and the excess return.
- **Close proxies:** lty, ltr and ik. The originals come from Ibbotson's
  commercial yearbook or use a different construction.
- **Taken from Goyal in both panels:** b/m, eqis and dfr. Their primary inputs
  are commercial (Value Line, Ibbotson) or survive only as discontinued print
  tables, so they are identical in Panels G and R and flagged as Goyal-sourced.

Prices come from CRSP month-end levels, not Shiller's monthly averages, because
Goyal's ratios use month-end prices.
