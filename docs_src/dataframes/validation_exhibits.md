## Description

The data-validation exhibits of Appendix C.3, built by `src/validate_data.py` (doit task `validate_data`) from Panels G and R.

**Table C1** reconciles each series of Panel R (rebuilt from CRSP, FRED and Shiller) with Goyal's version (Panel G). Each rebuilt series is held to the pre-registered correlation threshold for its source: 0.99 for Shiller, FRED and CRSP-index series, 0.97 for series built from stock-level or daily data (ntis, svar), and 0.95 for proxies (lty, ltr, tms, ik). The thresholds are read from `src/test_data_validation.py`, where they were frozen, so the table and the tests always agree. A failure is reported as a finding, not tuned away. The ik proxy fails, and the table says so. b/m, eqis and dfr are taken from Goyal in both panels (Appendix C.2), so they are listed without a test.

The caption, including every number in it, is generated with the table (`_output/table_C1.tex`).

**Figure C1 data** holds the monthly values behind Figure C1, in long format.

## Data Dictionary

Table C1 (`table_C1.parquet`):

- **series**: `str` Goyal code of the series.
- **frequency**: `str` monthly, or annual for series Goyal posts only annually (ik, eqis).
- **source**: `str` Primary source of the rebuilt series, or "Goyal, in both panels (not rebuilt)".
- **class**: `str` Threshold class: primary, constructed or proxy.
- **threshold**: `float64` Pre-registered minimum correlation.
- **n**: `Int64` Number of common observations.
- **corr**: `float64` Correlation of Panel R with Panel G.
- **mean_abs_gap**: `float64` Mean absolute difference, in the series' units (logs for d/p, d/y, e/p, d/e; decimals otherwise).
- **max_abs_gap**: `float64` Largest absolute difference.
- **date_max_gap**: `datetime64[ns]` Date of the largest difference (empty when the series are identical).
- **result**: `str` PASS, FAIL, or "from Goyal".

Figure C1 data (`figure_C1_data.parquet`):

- **date**: `datetime64[ns]` Month end.
- **series**: `str` d/p, ntis, svar or dfy.
- **panel_R**: `float64` Rebuilt value.
- **panel_G**: `float64` Goyal's value.
- **difference**: `float64` panel_R - panel_G.
