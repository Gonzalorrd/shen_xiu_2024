# Project Overview

## Can Machines Learn Weak Signals? A replication and extension

Shen and Xiu (2024) show that when each predictor carries only a weak signal,
shrinking every coefficient (Ridge) beats a naive forecast out of sample, while
selecting a few predictors (Lasso) cannot, whatever its tuning, even when the
true model is sparse. This project rebuilds that evidence as a reproducible
pipeline and extends it:

- **Replication.** The Monte Carlo of Figure 5 and Table 1, and the market
  equity premium row of Table 2 ("Finance 1"), on the Welch--Goyal predictors.
- **Data.** The predictors are rebuilt from primary sources (CRSP, FRED, Shiller)
  and reconciled, series by series, against Goyal's posted file.
- **Update.** The equity-premium exercise is rerun through 2025.
- **Extension.** Ridge against Lasso at monthly, quarterly, semi-annual and annual
  frequency, with forecast-comparison tests and the diagnostics the paper's
  theory points to.

Everything on this site is produced by `doit` from a clean clone of the
repository, and the report takes every table, figure and number from the same
pipeline.

| Page | What it covers |
|---|---|
| [Goals](project_overview/goals) | The questions the project answers and how success is judged |
| [Data Sources](project_overview/data_sources) | Where each series comes from, and what is rebuilt versus taken from Goyal |
| [Methodology](project_overview/methodology) | Forecasting design, models, tests and the extension |

```{toctree}
:maxdepth: 1
:caption: Project Details

project_overview/goals
project_overview/data_sources
project_overview/methodology
```
