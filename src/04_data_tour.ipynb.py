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
# Finance 1 forecasts the annual target from the 16 predictors of
# `finance1_panel_G` and `finance1_panel_R` in an expanding window (Appendix
# B.3, `src/expanding_window.py`). To forecast year $t$, a model is trained on
# every pair $(y_s, x_{s-1})$ from the first training year up to $s = t - 1$,
# and then forecasts $y_t$ from $x_{t-1}$. In each window the predictors are
# standardized with that window's own mean and standard deviation, the tuning
# parameters are chosen again by cross-validation, and the benchmark
# $\bar{y}_t$ is the prevailing mean, the window's average $y$. Over the
# forecast years,
#
# $$R^2_{oos} = 100 \left(1 - \frac{\sum_t (y_t - \hat{y}_t)^2}{\sum_t (y_t - \bar{y}_t)^2}\right).$$
#
# The table runs OLS through the same runner as Table 2 (`run_finance1.py`):
# on both panels over the paper's sample, and on Panel R through its last year
# for the update. OLS has no tuning and no randomness, so this one number
# checks the data, the timing and the R2oos formula together.

# %%
import expanding_window as ew
import finance1_exhibits as fx
import finance1_files as files
import run_finance1 as rf
import run_update as ru

finance1 = {p: bp.load_finance1_panel(p) for p in bp.PANELS}
update_end = ru.last_year(finance1[ru.UPDATE_PANEL])


def ols_run(panel, end=rf.REPLICATION_END):
    """OLS forecasts of the Finance 1 target, as run_finance1.py makes them."""
    return rf.run_one(finance1[panel], panel, bp.FINANCE1_TARGET, "OLS", 0, end=end)


def window_summary(run):
    """The expanding window behind one run, and its R2oos."""
    years = pd.DatetimeIndex(run["date"]).year
    return {
        "training from": int(rf.FIRST_TRAIN),
        "first forecast": years.min(),
        "last forecast": years.max(),
        "forecasts": len(run),
        "first window (years)": run["n_train"].iloc[0],
        "last window (years)": run["n_train"].iloc[-1],
        "OLS R2oos (%)": round(ew.r2oos(run), 2),
    }


ols_runs = {(p, "replication"): ols_run(p) for p in bp.PANELS}
ols_runs[(ru.UPDATE_PANEL, "update")] = ols_run(ru.UPDATE_PANEL, end=update_end)
design = pd.DataFrame(
    [
        {"panel": p, "run": name, **window_summary(run)}
        for (p, name), run in ols_runs.items()
    ]
)
print(
    f"OLS on Panel G, {rf.FORECAST_START}-{rf.REPLICATION_END}: "
    f"{ew.r2oos(ols_runs[('G', 'replication')]):.2f}%; "
    f"the paper's Table 2: {fx.PAPER_R2OOS['OLS']:.2f}%."
)
design

# %% [markdown]
# Our Finance 1 row of Table 2 comes from the committed R2oos,
# `data_manual/finance1_r2oos_G.csv` and `finance1_r2oos_R.csv`: one row per
# panel, model and seed. `run_finance1.py` writes them in the opt-in doit task
# `run_finance1` (under an hour per panel on 8 cores), so a clean clone reads
# them instead of rerunning. Every model but OLS is run under each seed, which
# changes the CV folds, the tree randomness and the SGD order (Appendix
# B.6(2)). The number we report is the median across seeds, with the 5-95%
# band of the seeds next to it; `finance1_exhibits.table_b1` computes both
# from those files, here and for the report's Table B1.

# %%
results = fx.load_results()
seeds = results.groupby(["panel", "model"]).size()
ols_file = results[results["model"] == "OLS"].set_index("panel")["r2oos"]
ols_live = pd.Series({p: ew.r2oos(ols_runs[(p, "replication")]) for p in bp.PANELS})
print(
    f"Committed R2oos: {len(results)} rows, {seeds.max()} seeds per model and "
    f"{seeds.min()} for OLS. Largest gap between its OLS rows and the runs above: "
    f"{(ols_file - ols_live).abs().max():.1e} points."
)
fx.table_b1(results).set_index("model").rename(index=fx.LABELS).round(2)

# %% [markdown]
# The update (Appendix C.4) keeps the design, the models, the grids and the
# seeds, and moves only the end of the sample: Panel R through its last year.
# `run_update.py` reuses the replication's Panel R forecasts and adds the new
# years; its R2oos are committed too (`data_manual/finance1_update_r2oos.csv`,
# with the year they end in). `finance1_exhibits.table_c2` sets the three
# versions side by side, as in the report's Table C2.

# %%
update_results = pd.read_csv(files.update_results())
committed_end = fx.update_end_year(update_results)
print(
    f"The committed update ends in {committed_end}; Panel R's last year is {update_end}."
)
table_c2 = fx.table_c2(results, update_results, committed_end)
table_c2.set_index("model").rename(index=fx.LABELS).round(2)

# %% [markdown]
# Why the median: the seeds of one model can land far apart. Each dot is one
# seed on Panel G, spread vertically only so that the dots do not overlap; the
# tick is their median, the line under them the 5-95% band, and the diamond
# the paper's number. OLS has a single run, far to the left, so it stays in
# the tables.

# %%
from validate_data import BASELINE, COLOR_G, GRID, INK, INK_SECONDARY, SURFACE

seeds_g = seeds.loc[fx.FIGURE_PANEL]
chart_models = [m for m in fx.PAPER_R2OOS if seeds_g.get(m, 0) > 1]
row = {m: k for k, m in enumerate(chart_models)}
labels = [fx.LABELS[m] for m in chart_models]
dots = results[
    (results["panel"] == fx.FIGURE_PANEL) & results["model"].isin(chart_models)
]
summary = fx.seed_summary(dots).set_index("model").loc[chart_models]
jitter = np.random.default_rng(0).uniform(-0.2, 0.2, len(dots))
band_y = 0.36  # the band sits just under each row of dots

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=[x for m in chart_models for x in (*summary.loc[m, ["low", "high"]], None)],
        y=[y for k in row.values() for y in (k + band_y, k + band_y, None)],
        text=[t for a in labels for t in (f"{a}: 5th pct.", f"{a}: 95th pct.", "")],
        mode="lines",
        line={"color": INK_SECONDARY, "width": 2},
        hovertemplate="%{text} %{x:.2f}%<extra></extra>",
        name="5-95% band of the seeds",
        legendrank=3,
    )
)
fig.add_trace(
    go.Scatter(
        x=dots["r2oos"],
        y=dots["model"].map(row) + jitter,
        customdata=np.column_stack([dots["model"].map(fx.LABELS), dots["seed"]]),
        mode="markers",
        marker={"size": 8, "color": COLOR_G, "line": {"color": SURFACE, "width": 1.5}},
        hovertemplate="%{customdata[0]}, seed %{customdata[1]}: %{x:.2f}%<extra></extra>",
        name="one seed",
        legendrank=1,
    )
)
fig.add_trace(
    go.Scatter(
        x=summary["median"],
        y=list(row.values()),
        text=labels,
        mode="markers",
        marker={"symbol": "line-ns", "size": 22, "line": {"color": INK, "width": 2.5}},
        hovertemplate="%{text}: median %{x:.2f}%<extra></extra>",
        name="median of the seeds",
        legendrank=2,
    )
)
fig.add_trace(
    go.Scatter(
        x=[fx.PAPER_R2OOS[m] for m in chart_models],
        y=list(row.values()),
        text=labels,
        mode="markers",
        marker={
            "symbol": "diamond",
            "size": 11,
            "color": INK,
            "line": {"color": SURFACE, "width": 2},
        },
        hovertemplate="%{text}: paper %{x:.2f}%<extra></extra>",
        name="paper (Table 2)",
        legendrank=4,
    )
)
fig.add_vline(x=0, line={"color": BASELINE, "width": 1})
fig.update_layout(
    title=(
        f"Finance 1 on Panel {fx.FIGURE_PANEL}, {rf.FORECAST_START}-"
        f"{rf.REPLICATION_END}: R2oos under each of {seeds_g.max()} seeds"
    ),
    plot_bgcolor=SURFACE,
    paper_bgcolor=SURFACE,
    height=480,
    legend={"orientation": "h", "x": 0, "y": -0.16},
    margin={"t": 60, "l": 80, "r": 20, "b": 40},
)
fig.update_xaxes(
    title="R2oos", ticksuffix="%", gridcolor=GRID, zeroline=False, linecolor=BASELINE
)
fig.update_yaxes(
    tickvals=list(row.values()),
    ticktext=labels,
    range=[len(chart_models) - 0.4, -0.6],
    showgrid=False,
    zeroline=False,
)
fig

# %% [markdown]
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
import run_finance1 as rf
import simulate_dgp as dgp
from settings import MC_GLMNET_DRAWS

# The Table 2 windows, with run_finance1.py's dates, as in section 8.1.
pairs = ew.make_design(finance1_g, bp.FINANCE1_TARGET, bp.FINANCE1_PREDICTORS)
pairs = pairs.loc[rf.FIRST_TRAIN : rf.REPLICATION_END]
origins = pairs.loc[rf.FORECAST_START :].index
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
