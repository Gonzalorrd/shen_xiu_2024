# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 04. A tour of the cleaned data
#
# This notebook walks through the predictor panels that the replication
# (Table 2, Finance 1) and the extension are built on. It shows what is in
# them, how the rebuilt data compare with Goyal's, which target Finance 1 uses
# and why, and the known problems in the data. Every number below is computed
# from the files `doit` builds; none is typed by hand.
#
# The panel contract (file names, timing, units) is in the docstring of
# `src/build_predictors.py`. In one line: row *t* holds the predictors observed
# at the end of period *t* and the return earned during *t*, so a forecast of
# *y_t* uses `panel[PREDICTORS].shift(1)`.

# %%
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from IPython.display import Image

import build_predictors as bp
import validate_data
from settings import config
from test_data_validation import (
    KNOWN_GOYAL_INDEX_ERRORS,
    KNOWN_SHEET_DISCREPANCY_DATES,
)

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
PAPER_FIRST_YEAR, PAPER_LAST_YEAR = 1948, 2021  # Table 2 targets
# Embed the interactive charts as HTML, so they survive the HTML export.
pio.renderers.default = "notebook_connected"

# %% [markdown]
# ## 1. The panels at a glance
#
# There are two versions of the data. **Panel G** is built from Amit Goyal's
# posted workbook, the source the paper names. **Panel R** rebuilds the same
# inputs from primary sources: CRSP (through WRDS), FRED and Robert Shiller's
# data. Both go through the same aggregation and predictor code. Each comes at
# four frequencies (the extension's ladder) plus an annual Finance 1 panel with
# all 16 predictors.

# %%
panels = {
    (p, freq): bp.load_panel(p, freq) for p in bp.PANELS for freq in bp.FREQUENCIES
}
panels.update({(p, "finance1"): bp.load_finance1_panel(p) for p in bp.PANELS})
inventory = pd.DataFrame(
    [
        {
            "panel": p,
            "file": freq,
            "rows": len(df),
            "columns": df.shape[1],
            "first": df.index.min().date(),
            "last": df.index.max().date(),
            "missing values": int(df.isna().sum().sum()),
        }
        for (p, freq), df in panels.items()
    ]
)
inventory

# %% [markdown]
# ## 2. How close is the rebuilt data to Goyal's?
#
# Table C1 compares each series we rebuild with Goyal's version, against
# correlation thresholds fixed before any data was pulled (Appendix C.3):
# 0.99 for Shiller, FRED and CRSP-index series, 0.97 for series built from
# stock-level or daily data, 0.95 for proxies. b/m, eqis and dfr cannot be
# rebuilt (their sources are commercial or discontinued), so both panels take
# them from Goyal.

# %%
table_c1 = pd.read_parquet(bp.DATA_DIR / "table_C1.parquet")
monthly_r = panels[("R", "monthly")]
print(
    validate_data.table_c1_caption(
        table_c1, monthly_r.index.min(), monthly_r.index.max()
    )
)
table_c1

# %% [markdown]
# Figure C1 overlays four of the series. The difference R - G is drawn
# underneath, because two overlapping lines hide small gaps.

# %%
print(
    validate_data.figure_c1_caption(
        table_c1, monthly_r.index.min(), monthly_r.index.max()
    )
)
Image(filename=str(OUTPUT_DIR / "figure_C1.png"))

# %% [markdown]
# ## 3. The Finance 1 target
#
# The paper says its data were "processed using Giannone et al.'s methodology"
# (footnote 16). Giannone, Lenza and Primiceri's replication code defines the
# annual equity premium as
#
# $$y_t = \log(P_t + D12_t) - \log P_{t-1} - \log(1 + R^f_t),$$
#
# with Goyal's S&P 500 level *P*, 12-month dividends *D12* and annual
# risk-free rate. This is `eq_prem_glp` (`bp.FINANCE1_TARGET`). The other
# premia stay in the panels as robustness rows. The table shows how close they
# are over the paper's sample, in percent per year.

# %%
finance1_g = panels[("G", "finance1")]
finance1_r = panels[("R", "finance1")]
in_paper_sample = finance1_g.index.year.to_series().between(
    PAPER_FIRST_YEAR, PAPER_LAST_YEAR
).to_numpy()
premia = [bp.FINANCE1_TARGET, "eq_prem_log_rfcomp", "eq_prem_log", "eq_prem"]
sample = finance1_g.loc[in_paper_sample, premia]
target_summary = pd.DataFrame(
    {
        "mean (%)": 100 * sample.mean(),
        "std. dev. (%)": 100 * sample.std(),
        "corr. with eq_prem_glp": sample.corr()[bp.FINANCE1_TARGET],
        "corr. Panel R vs G": [
            finance1_r.loc[in_paper_sample, c].corr(sample[c]) for c in premia
        ],
    }
).round(4)
target_summary

# %% [markdown]
# The target is almost the same in both panels, because Goyal's S&P 500 level
# is CRSP's, his dividends are Shiller's and his T-bill rate is FRED's. Any
# difference between the replication on Panel G and on Panel R therefore comes
# from the predictors, not the target.
#
# The chart shows the target over the whole sample. The shaded years are the
# update (Appendix C, Part II): they were not in the paper.

# %%
COLOR_SERIES = validate_data.COLOR_R
SURFACE, GRID, BASELINE = validate_data.SURFACE, validate_data.GRID, validate_data.BASELINE
target = finance1_g[bp.FINANCE1_TARGET]
target = target[target.index.year >= PAPER_FIRST_YEAR]
fig = go.Figure(
    go.Scatter(
        x=target.index.year,
        y=100 * target,
        mode="lines+markers",
        line={"color": COLOR_SERIES, "width": 2},
        marker={"size": 5, "color": COLOR_SERIES},
        hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
    )
)
fig.add_vrect(
    x0=PAPER_LAST_YEAR + 0.5,
    x1=target.index.year.max() + 0.5,
    fillcolor=GRID,
    opacity=0.6,
    line_width=0,
    annotation_text="update",
    annotation_position="top left",
)
fig.add_hline(y=0, line={"color": BASELINE, "width": 1})
fig.update_layout(
    title="Finance 1 target: annual log equity premium (GLP definition), Panel G",
    yaxis_title="Percent per year",
    plot_bgcolor=SURFACE,
    paper_bgcolor=SURFACE,
    hovermode="x unified",
    height=420,
    margin={"t": 60, "l": 60, "r": 20, "b": 40},
)
fig.update_xaxes(showgrid=False, linecolor=BASELINE)
fig.update_yaxes(gridcolor=GRID, zeroline=False)
fig

# %% [markdown]
# ## 4. The 16 predictors: scale and persistence
#
# Summary statistics of the Finance 1 predictors (Panel G) over the years that
# enter Table 2 as regressors (1947-2020, since *x* is lagged one year). The
# first-order autocorrelation matters: the valuation ratios are close to a
# unit root, which biases in-sample predictive regressions (Stambaugh 1999) and
# is one reason this literature judges forecasts out of sample (Welch and Goyal
# 2008).

# %%
regressor_years = finance1_g.index.year.to_series().between(
    PAPER_FIRST_YEAR - 1, PAPER_LAST_YEAR - 1
).to_numpy()
x = finance1_g.loc[regressor_years, bp.FINANCE1_PREDICTORS]
predictor_summary = pd.DataFrame(
    {
        "mean": x.mean(),
        "std. dev.": x.std(),
        "min": x.min(),
        "max": x.max(),
        "AR(1)": x.apply(lambda s: s.autocorr(1)),
        "source": [
            "Goyal (both panels)" if c in bp.GOYAL_SOURCED else "rebuilt in Panel R"
            for c in bp.FINANCE1_PREDICTORS
        ],
    }
).round(4)
persistent = predictor_summary.index[predictor_summary["AR(1)"] > 0.8].tolist()
print(f"{len(persistent)} of 16 predictors have AR(1) above 0.8: {', '.join(persistent)}")
predictor_summary

# %% [markdown]
# ## 5. The frequency ladder (for the extension)
#
# The extension forecasts at 1, 3, 6 and 12 months. Its target `TARGET` is the
# log premium on compounded T-bills, so a k-month target is exactly the sum of
# the k monthly ones. The GLP target is annual only: it adds 12 months of
# dividends, so it would not add up across months. The last column checks the
# identity on the built files.

# %%
def sum_of_monthly(monthly, k):
    """Sum a monthly series over calendar k-month periods ending in months k, 2k, ..., 12."""
    end_month = ((monthly.index.month - 1) // k + 1) * k
    period_end = pd.to_datetime(
        pd.DataFrame({"year": monthly.index.year, "month": end_month, "day": 1})
    ) + pd.offsets.MonthEnd(0)
    return monthly.groupby(period_end.to_numpy()).sum()


monthly_target = panels[("G", "monthly")][bp.TARGET]
ladder = pd.DataFrame(
    [
        {
            "frequency": freq,
            "months": k,
            "observations": len(panels[("G", freq)]),
            "mean (%)": 100 * panels[("G", freq)][bp.TARGET].mean(),
            "std. dev. (%)": 100 * panels[("G", freq)][bp.TARGET].std(),
            "max |k-month - sum of monthly|": np.abs(
                panels[("G", freq)][bp.TARGET].to_numpy()
                - sum_of_monthly(monthly_target, k).to_numpy()
            ).max(),
        }
        for freq, k in bp.FREQUENCIES.items()
    ]
)
ladder

# %% [markdown]
# ## 6. Inflation is published with a lag
#
# CPI for month *t* comes out around the middle of month *t+1*, so `infl` in
# row *t* is not yet known at the end of *t*. Every panel also has `infl_pit`,
# lagged for the release. Finance 1 uses `infl`, as the paper did; the
# extension's real-time forecasts should use `infl_pit`.

# %%
pit = pd.DataFrame(
    [
        {
            "frequency": freq,
            "corr(infl, infl_pit)": panels[("G", freq)]["infl"].corr(
                panels[("G", freq)]["infl_pit"]
            ),
            "mean |infl - infl_pit| (pp)": 100
            * (panels[("G", freq)]["infl"] - panels[("G", freq)]["infl_pit"])
            .abs()
            .mean(),
        }
        for freq in bp.FREQUENCIES
    ]
).round(4)
pit

# %% [markdown]
# ## 7. Known problems in the data
#
# These were found while building and validating the panels. Each one is
# pinned by a test in `src/test_data_validation.py`, so a new vintage of
# Goyal's file that fixes or adds a problem makes the test fail instead of
# passing silently.
#
# - **Goyal's Index in 2017-11** disagrees with CRSP's S&P 500 level (his own
#   CRSP returns agree with CRSP). It moves Panel G's d/p, e/p and d/y that
#   month.
# - **Goyal's sheets disagree with each other** on a few dates: his Quarterly
#   and Annual sheets are not always aggregates of his Monthly sheet.
# - **ik** is rebuilt from a BEA proxy and fails its pre-registered threshold
#   (Table C1). Panel R keeps the proxy, as planned, and reports the failure.
# - **Goyal's annual Rfree changed definition** between the file Giannone et
#   al. used (2015: the December T-bill yield) and today's. We apply their
#   formula to today's file.
# - **October 2025 CPI** was never published. The single missing month is
#   filled geometrically from its neighbours, as Goyal's file does.

# %%
known = pd.DataFrame(
    [{"sheet": "monthly", "series": "Index", "dates": len(KNOWN_GOYAL_INDEX_ERRORS),
      "first": min(KNOWN_GOYAL_INDEX_ERRORS).date(), "last": max(KNOWN_GOYAL_INDEX_ERRORS).date(),
      "problem": "Index differs from CRSP's S&P 500 level"}]
    + [
        {"sheet": sheet, "series": series, "dates": len(dates),
         "first": min(pd.to_datetime(dates)).date(), "last": max(pd.to_datetime(dates)).date(),
         "problem": "Monthly sheet does not aggregate to this sheet"}
        for (sheet, series), dates in KNOWN_SHEET_DISCREPANCY_DATES.items()
    ]
)  # fmt: skip
known

# %% [markdown]
# ## 8. Sections from the rest of the team
#
# The panels feed three workstreams. Each owner adds a short section here
# showing how their part uses the data.
#
# ### 8.1 Finance 1 replication and update (Alexander)
#
# *To be added: the expanding-window design on `finance1_panel_G` and
# `finance1_panel_R`, and where Table 2's numbers come from.*
#
# ### 8.2 Monte Carlo (Emilio)
#
# *To be added: the Figure 5 simulation does not use these panels; a note on
# how its design mirrors Finance 1 (n, p, signal strength).*

# %% [markdown]
# ### 8.3 Extension (Fernando)
#
# The extension asks whether Ridge's advantage over Lasso depends on how
# often we forecast. It uses the frequency panels of section 5 (Panel G):
#
# - **One step ahead at every frequency** (design B). At each rung we forecast
#   the next period's return: the next month, quarter, half-year or year.
#   Targets never overlap, so every rung covers the same months, cut into
#   fewer and longer periods.
# - **Expanding window.** Training starts in 1948 and the first forecast is in
#   1965, as in Finance 1. Ridge and Lasso are re-tuned at every forecast date
#   by 10-fold CV on the same folds, and the whole run is repeated over 20
#   seeds; numbers are medians across seeds. OLS is the unregularized reference.
# - **Point-in-time inflation.** The 14 monthly predictors use `infl_pit`
#   instead of `infl`, so every forecast uses only data published by then
#   (section 6).
#
# The table shows the ladder as the extension uses it, read from its output.
# Equal "months covered" on every row confirms that the targets tile the
# sample without overlapping. The last column is the predictor-to-observation
# ratio in the first window: it grows as the frequency gets coarser.

# %%
import extension_exhibits as ee
import run_extension as rx

results, _ = ee.load_outputs("G")
by_model = ee.results_by_rung(results)
ridge, lasso, ols = by_model["ridge"], by_model["lasso"], by_model["ols"]
gap = by_model["ridge_minus_lasso"]

uses_pit = "infl_pit" in rx.EXTENSION_PREDICTORS and "infl" not in rx.EXTENSION_PREDICTORS
print(
    f"{len(rx.EXTENSION_PREDICTORS)} predictors; release-lagged inflation (infl_pit) "
    f"instead of infl: {uses_pit}"
)
ladder_in_use = pd.DataFrame(
    {
        "months per period": ridge["months"],
        "forecasts": ridge["n_forecasts"],
        "months covered": ridge["months"] * ridge["n_forecasts"],
        "first forecast": pd.to_datetime(ridge["first_forecast"]).dt.date,
        "last forecast": pd.to_datetime(ridge["last_forecast"]).dt.date,
        "first window (obs.)": ridge["n_train_first"].astype(int),
        "p / n, first window": ridge["p_over_n_first"].round(2),
    }
)
ladder_in_use

# %% [markdown]
# **Results.** Out-of-sample R² against the historical mean, in percent, and
# the Ridge − Lasso gap in percentage points, with its 90% block-bootstrap
# band. The Diebold–Mariano p-value tests whether Ridge's squared errors are
# smaller than Lasso's (one-sided).

# %%
results_table = pd.DataFrame(
    {
        "Ridge (%)": 100 * ridge["r2oos"],
        "Lasso (%)": 100 * lasso["r2oos"],
        "OLS (%)": 100 * ols["r2oos"],
        "Ridge - Lasso (pp)": 100 * gap["r2oos"],
        "band, 5%": 100 * gap["r2oos_boot_lo"],
        "band, 95%": 100 * gap["r2oos_boot_hi"],
        "DM p-value": gap["dm_pvalue"],
        "seeds with Ridge ahead (%)": 100 * gap["share_seeds_ridge_better"],
    }
).round(3)
results_table

# %% [markdown]
# The two hypotheses and their decision rules were committed in the README
# before any result existed, and `extension_exhibits.py` applies them. H1:
# Ridge beats Lasso at every frequency. H2: the gap narrows as the frequency
# gets coarser.

# %%
holds, significant = ee.h1_verdict(gap["r2oos"], gap["dm_pvalue"])
print(
    f"H1: Ridge ahead at {holds} of {len(gap)} frequencies, significant at "
    f"{significant} (one-sided DM, {ee.SIGNIFICANCE:.0%} level)."
)
print(f"H2: {ee.h2_verdict(gap['r2oos'])}.")
print(
    f"Ridge beats the historical mean at {int((ridge['r2oos'] > 0).sum())} "
    f"of {len(ridge)} frequencies."
)

# %% [markdown]
# Figure C3 of the report shows the same numbers. Section 5 of the report
# reads the H2 result with Figure C4: nothing points to stronger signals at
# coarser frequencies, while coarser rungs leave fewer observations per
# predictor (the p / n column above). That suggests Lasso suffers more from
# small samples than Ridge does, though the diagnostics do not test it.

# %%
Image(filename=str(OUTPUT_DIR / "figure_c3_extension.png"))
