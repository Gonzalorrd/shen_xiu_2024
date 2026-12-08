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
# The Monte Carlo of Figure 5 and Table 1 does not read these panels. It
# simulates its own samples (`src/simulate_dgp.py`): *n* observations of *p*
# correlated predictors, with the signal strength set by the population R²
# and the sparsity by *q*, the expected share of non-zero coefficients. It is
# a controlled setting for the question Finance 1 asks on real data: when
# signals are weak, does Ridge beat Lasso, and how often does Lasso's
# cross-validation pick the zero predictor?
#
# The table puts the three simulated panels next to the Finance 1 design on
# Panel G. The Finance 1 rows are its first and last training windows, counted
# from the training pairs (*y_s*, *x_{s-1}*) that the Finance 1 engine
# (`src/expanding_window.py`) forms.

# %%
import expanding_window as ew
import make_monte_carlo_numbers as mcn
import monte_carlo_exhibits as mce
import simulate_dgp as dgp
from settings import MC_GLMNET_DRAWS

FINANCE1_FIRST_FORECAST = 1965  # Appendix B.3: Table 2 forecasts 1965-2021

pairs = ew.make_design(finance1_g, bp.FINANCE1_TARGET, bp.FINANCE1_PREDICTORS)
pairs = pairs.loc[str(PAPER_FIRST_YEAR) : str(PAPER_LAST_YEAR)]
origins = pairs.loc[str(FINANCE1_FIRST_FORECAST) :].index
designs = pd.DataFrame(
    [
        {"design": f"Monte Carlo, panel {letter}", "n": dgp.N_OBS,
         "p": dgp.N_FEATURES, "population R² (%)": 100 * r2, "q": q}
        for (q, r2), letter in mcn.PANEL_LETTERS.items()
    ]
    + [
        # Training pairs before the origin: the window the engine fits for it.
        {"design": f"Finance 1, window for {origin.year}",
         "n": pairs.index.get_loc(origin), "p": len(bp.FINANCE1_PREDICTORS),
         "population R² (%)": np.nan, "q": np.nan}
        for origin in (origins[0], origins[-1])
    ]
).set_index("design")  # fmt: skip
designs.insert(2, "p / n", (designs["p"] / designs["n"]).round(2))
designs

# %% [markdown]
# Finance 1's *p / n* falls from its first window to its last and brackets the
# simulation's, but with far fewer observations. Its signal strength and
# sparsity are not observable, so those cells are blank. The paper reads the
# weak-signal case off the outcomes instead. Table 1 reports, for each panel,
# the median relative prediction error Δ (below zero when the method beats the
# zero predictor) and #Zero, the number of samples in which cross-validation
# picks the largest λ on the path, the zero predictor. Below are ours, from the
# committed `glmnet` draws, next to the paper's.

# %%
draws = mce.load_draws(MC_GLMNET_DRAWS)
n_replications = draws.groupby(["q", "r2", "method"]).size().unique()
print(f"Replications per panel and method: {', '.join(map(str, n_replications))}")
table_1 = mce.comparison_table(draws)
table_1["panel"] = [mcn.PANEL_LETTERS[key] for key in zip(table_1["q"], table_1["r2"])]
table_1_excerpt = (
    table_1[table_1["statistic"].isin(["Q2", "#Zero"])]
    .pivot_table(index=["panel", "method"], columns="statistic", values=["ours", "paper"])
    .swaplevel(axis=1)
    .reindex(columns=pd.MultiIndex.from_product([["Q2", "#Zero"], ["ours", "paper"]]))
    .rename(columns={"Q2": "median Δ"}, level=0)
    .round(3)
)
table_1_excerpt["#Zero"] = table_1_excerpt["#Zero"].astype(int)  # counts of samples
table_1_excerpt

# %% [markdown]
# Of the two symptoms, Finance 1 can observe the second: whether Lasso keeps no
# predictor at a forecast origin. The Finance 1 engine records the number of
# predictors each model keeps at every origin (`n_selected` in the output of
# `expanding_window.run`), and the extension records the share of seeds in which
# Lasso keeps none (`lasso_empty` in its diagnostics), the real-data
# counterpart of #Zero.

# %% [markdown]
# ### 8.3 Extension (Fernando)
#
# *To be added: the frequency ladder in use, overlapping targets, and the
# point-in-time inflation.*
