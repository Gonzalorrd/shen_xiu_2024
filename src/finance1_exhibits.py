"""Finance 1 exhibits: Table B1 and Figure B1 (Appendix B.5); Table C2 and Figure C2 (C.5).

``python finance1_exhibits.py update`` builds Table C2 (the Finance 1 row three
ways: Goyal's data 1965-2021, our rebuilt data 1965-2021, our rebuilt data
1965-latest) and the verdict (``update_verdict.txt``: do the B.6(3) signs and
rankings still hold over 1965-latest?) from committed R2oos alone: the
replication's and run_update.py's. ``python finance1_exhibits.py figure_c2``
draws Figure C2 (Figure B1 on Panel R through the latest year, with the years
after 2021 shaded) from the cumulative gains run_update.py commits, so it
needs neither the update's Panel R forecasts, which are never committed, nor
WRDS.

The replication's exhibits read run_finance1.py's committed results
(``finance1_files.py``: the R2oos of both panels, their robustness rows and the
Panel G forecasts), so they need neither the long runs nor WRDS, and write, to
OUTPUT_DIR:

- ``table_b1.tex`` and ``table_b1.csv``: our Finance 1 row of Table 2 next to
  the paper's. For each panel, the median R2oos across seeds (the reported
  number, Appendix B.6(2)) and the 5-95% seed band. Models not run yet show a
  dash.
- ``figure_b1.html`` (interactive, for the ChartBook site) and
  ``figure_b1.png`` (for the report): the cumulative difference in squared
  forecast errors between the prevailing-mean benchmark and each model, from
  1965, on Panel G (the Welch-Goyal diagnostic). It is scaled by the
  benchmark's total squared error, so each line ends exactly at the model's
  R2oos: a rising line means the model is beating the benchmark in those
  years. Each shrinkage method is drawn next to its sparse counterpart, the
  comparison the paper's claim is about; OLS has its own panel because its
  losses are an order of magnitude larger. A stochastic model is shown under
  its median seed, the seed whose R2oos is the median in Table B1. The PNG has
  no title: the report's caption takes its place.
- ``table_b1_robustness.tex`` and ``table_b1_robustness.csv``: the Finance 1
  row under the other targets (the robustness rows of run_finance1.py), each
  panel's median R2oos per model and target. Every column, the main target's
  included, uses the robustness rows' seeds, so the columns differ only in the
  target.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only; no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import finance1_files as files
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))

## The paper's Finance 1 row of Table 2 (R2oos, percent), in the paper's order.
PAPER_R2OOS = {
    "Ridge": 0.80,
    "Lasso": -12.19,
    "OLS": -81.08,
    "RF": 1.30,
    "GBRT": -14.21,
    "NN_l2": 1.41,
    "NN_l1": -10.31,
}
LABELS = {
    "Ridge": "Ridge",
    "Lasso": "Lasso",
    "OLS": "OLS/Ridgeless",
    "RF": "RF",
    "GBRT": "GBRT",
    "NN_l2": "NN(ℓ2)",
    "NN_l1": "NN(ℓ1)",
}
LATEX_LABELS = {**LABELS, "NN_l2": r"NN($\ell_2$)", "NN_l1": r"NN($\ell_1$)"}
## (shrinkage, selection) pairs: the comparisons behind the paper's claim.
PAIRS = [("Ridge", "Lasso"), ("RF", "GBRT"), ("NN_l2", "NN_l1")]
BAND_QUANTILES = (0.05, 0.95)
FIGURE_PANEL = "G"

## Colors (validated reference palette, slots 1-2) and chart ink.
SHRINKAGE_COLOR = "#257de0"
SELECTION_COLOR = "#f47230"
OLS_COLOR = "#666666"
GRID_COLOR = "#e7e7e7"
BASELINE_COLOR = "#c2c2c2"
INK = "#191919"
SECONDARY_INK = "#666666"


###############################################################################
## Table B1
###############################################################################


def seed_summary(results):
    """Median and 5-95% band of R2oos across seeds, per panel and model."""
    grouped = results.groupby(["panel", "model"])["r2oos"]
    low, high = BAND_QUANTILES
    return pd.DataFrame(
        {
            "median": grouped.median(),
            "low": grouped.quantile(low),
            "high": grouped.quantile(high),
            "n_seeds": grouped.size(),
        }
    ).reset_index()


def table_b1(results):
    """One row per model (paper order): the paper's R2oos, then each panel's median and band."""
    summary = seed_summary(results)
    table = pd.DataFrame(
        {"model": list(PAPER_R2OOS), "paper": list(PAPER_R2OOS.values())}
    )
    for panel in sorted(summary["panel"].unique()):
        part = summary[summary["panel"] == panel].set_index("model")
        for column in ["median", "low", "high", "n_seeds"]:
            table[f"{panel}_{column}"] = table["model"].map(part[column])
    return table


def _number(value):
    """Two decimals for a LaTeX table, with a minus sign rather than a hyphen."""
    text = f"{value:.2f}"
    if float(text) == 0:
        text = text.lstrip("-")  # "-0.00" would be a misleading sign
    return text.replace("-", "$-$")


def _cell(median, low, high, n_seeds):
    """'median [low, high]', just the median for a single seed, or a dash if not run."""
    if pd.isna(median):
        return "--"
    if n_seeds == 1:
        return _number(median)
    return f"{_number(median)} [{_number(low)}, {_number(high)}]"


def table_b1_latex(table):
    """LaTeX tabular for the report (booktabs)."""
    panels = sorted({c.split("_")[0] for c in table.columns if c.endswith("_median")})
    header = " & ".join(["Model", "Paper", *[f"Panel {p}" for p in panels]])
    lines = [
        r"\begin{tabular}{l r " + "r " * len(panels) + "}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
    ]
    for _, row in table.iterrows():
        cells = [
            _cell(
                row[f"{p}_median"],
                row[f"{p}_low"],
                row[f"{p}_high"],
                row[f"{p}_n_seeds"],
            )
            for p in panels
        ]
        lines.append(
            " & ".join([LATEX_LABELS[row["model"]], _number(row["paper"]), *cells])
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


###############################################################################
## Robustness rows: the Finance 1 row under the other targets
###############################################################################

MAIN_TARGET = "eq_prem_glp"  # build_predictors.FINANCE1_TARGET
RFCOMP_TARGET = "eq_prem_glp_rfcomp"  # build_predictors.FINANCE1_TARGET_RFCOMP
## The robustness table's columns: (target, premium, risk-free rate). "Annual" is
## the annual risk-free rate in Goyal's convention; "Comp." compounds the monthly
## rate. The simple and log premia use CRSP's S&P 500 total return.
ROBUSTNESS_COLUMNS = [
    (MAIN_TARGET, "GLP's premium", "Annual"),
    (RFCOMP_TARGET, "GLP's premium", "Comp."),
    ("eq_prem", "Simple premium", "Annual"),
    ("eq_prem_rfcomp", "Simple premium", "Comp."),
    ("eq_prem_log", "Log premium", "Annual"),
    ("eq_prem_log_rfcomp", "Log premium", "Comp."),
]


def table_b1_robustness(results, robustness):
    """Median R2oos per panel and model (paper order), one column per target.

    The main target's column is computed on the robustness rows' seeds, not on
    Table B1's 50, so the columns differ only in the target.
    """
    seeds = robustness["seed"].unique()
    main = results[results["seed"].isin(seeds)].assign(target=MAIN_TARGET)
    both = pd.concat([main, robustness], ignore_index=True)
    medians = both.groupby(["panel", "model", "target"])["r2oos"].median()
    rows = pd.MultiIndex.from_product(
        [sorted(both["panel"].unique()), list(PAPER_R2OOS)], names=["panel", "model"]
    )
    columns = [target for target, _, _ in ROBUSTNESS_COLUMNS]
    return medians.unstack("target").reindex(index=rows, columns=columns).reset_index()


def table_b1_robustness_latex(table):
    """LaTeX tabular for the report (booktabs): one block per panel."""
    targets = [target for target, _, _ in ROBUSTNESS_COLUMNS]
    groups = {}  # premium -> number of columns, in column order
    for _, premium, _ in ROBUSTNESS_COLUMNS:
        groups[premium] = groups.get(premium, 0) + 1
    spans, first = [], 2
    for premium, width in groups.items():
        spans.append((premium, first, first + width - 1))
        first += width
    lines = [
        r"\begin{tabular}{l " + "r " * len(targets) + "}",
        r"\toprule",
        " & ".join(
            ["", *[rf"\multicolumn{{{b - a + 1}}}{{c}}{{{p}}}" for p, a, b in spans]]
        )
        + r" \\",
        "".join(rf"\cmidrule(lr){{{a}-{b}}}" for _, a, b in spans),
        " & ".join(["Model", *[rate for _, _, rate in ROBUSTNESS_COLUMNS]]) + r" \\",
    ]
    for panel, part in table.groupby("panel", sort=True):
        lines += [
            r"\midrule",
            rf"\multicolumn{{{len(targets) + 1}}}{{l}}{{\textit{{Panel {panel}}}}} \\",
        ]
        for _, row in part.iterrows():
            cells = ["--" if pd.isna(row[t]) else _number(row[t]) for t in targets]
            lines.append(" & ".join([LATEX_LABELS[row["model"]], *cells]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


###############################################################################
## Figure B1
###############################################################################


def median_seed(results, panel, model):
    """The seed whose R2oos is the median (the lower middle one for an even count)."""
    part = results[(results["panel"] == panel) & (results["model"] == model)]
    ordered = part.sort_values(["r2oos", "seed"]).reset_index(drop=True)
    return int(ordered.loc[(len(ordered) - 1) // 2, "seed"])


def cumulative_gain(forecasts):
    """100 x cumulative (benchmark - model) squared error / benchmark's total; ends at R2oos.

    Indexed by the forecast year (the year whose premium is forecast).
    """
    bench = (forecasts["y"] - forecasts["benchmark"]) ** 2
    model = (forecasts["y"] - forecasts["y_hat"]) ** 2
    return pd.Series(
        100 * np.cumsum(bench - model).to_numpy() / bench.sum(),
        index=pd.DatetimeIndex(forecasts["date"]).year.rename("year"),
    )


def label_offsets(end_values, span, gap=0.07, shift=7):
    """Vertical offsets (points) that pull apart end labels closer than ``gap`` x span."""
    offsets = [0] * len(end_values)
    if len(end_values) == 2 and abs(end_values[0] - end_values[1]) < gap * span:
        higher = 0 if end_values[0] >= end_values[1] else 1
        offsets[higher], offsets[1 - higher] = shift, -shift
    return offsets


def figure_b1_paths(results, forecasts, panel=FIGURE_PANEL):
    """Cumulative-gain path of every model that was run, under its median seed."""
    paths = {}
    for model in PAPER_R2OOS:
        if not ((results["panel"] == panel) & (results["model"] == model)).any():
            continue
        seed = median_seed(results, panel, model)
        rows = forecasts[
            (forecasts["panel"] == panel)
            & (forecasts["model"] == model)
            & (forecasts["seed"] == seed)
        ].sort_values("date")
        paths[model] = cumulative_gain(rows)
    return paths


def _panels(paths):
    """Subplot contents: the three (shrinkage, selection) pairs, then OLS alone."""
    panels = [
        (
            f"{LABELS[a]} vs {LABELS[b]}",
            [
                (m, c)
                for m, c in [(a, SHRINKAGE_COLOR), (b, SELECTION_COLOR)]
                if m in paths
            ],
        )
        for a, b in PAIRS
    ]
    panels.append((LABELS["OLS"], [("OLS", OLS_COLOR)] if "OLS" in paths else []))
    return panels


def _span(paths, series):
    """Vertical range of a panel's lines (1 if empty or flat)."""
    values = [v for model, _ in series for v in paths[model].values]
    span = (max(values) - min(values)) if values else 0.0
    return span or 1.0


B1_TITLE = f"Figure B1. Cumulative gain over the prevailing mean, Panel {FIGURE_PANEL}, 1965-2021"
SHADE_COLOR = "#efefef"


def figure_b1_html(paths, title=B1_TITLE, shade_from=None):
    """Interactive 2 x 2 small multiples; the three pair panels share one y scale.

    ``shade_from`` (a year) shades that year onward, e.g. the update's new years.
    """
    panels = _panels(paths)
    fig = make_subplots(rows=2, cols=2, subplot_titles=[title for title, _ in panels])
    pair_series = [s for _, series in panels[:3] for s in series]
    for k, (_, series) in enumerate(panels):
        row, col = divmod(k, 2)
        span = _span(paths, pair_series if k < 3 else series)
        ends = [paths[model].values[-1] for model, _ in series]
        for (model, color), offset in zip(series, label_offsets(ends, span)):
            path = paths[model]
            fig.add_trace(
                go.Scatter(
                    x=path.index, y=path.values, name=LABELS[model], mode="lines",
                    line={"color": color, "width": 2},
                    hovertemplate=f"{LABELS[model]}<br>%{{x}}: %{{y:.2f}}%<extra></extra>",
                ),
                row=row + 1, col=col + 1,
            )  # fmt: skip
            fig.add_annotation(
                x=path.index[-1], y=path.values[-1], text=f"{LABELS[model]} {path.values[-1]:.2f}",
                xanchor="left", yshift=offset, showarrow=False, font={"color": INK, "size": 11},
                row=row + 1, col=col + 1,
            )  # fmt: skip
        fig.add_hline(
            y=0, line={"color": BASELINE_COLOR, "width": 1}, row=row + 1, col=col + 1
        )
        if shade_from is not None and series:
            last = max(paths[model].index[-1] for model, _ in series)
            fig.add_vrect(
                x0=shade_from - 0.5, x1=last + 0.5, fillcolor=SHADE_COLOR, line_width=0,
                layer="below", row=row + 1, col=col + 1,
            )  # fmt: skip
    pair_values = [paths[m].values for m, _ in pair_series]
    if pair_values:
        low = min(v.min() for v in pair_values)
        high = max(v.max() for v in pair_values)
        pad = 0.05 * (high - low or 1)
        for k in range(3):
            fig.update_yaxes(
                range=[low - pad, high + pad], row=k // 2 + 1, col=k % 2 + 1
            )
    fig.update_xaxes(
        showgrid=False, linecolor=BASELINE_COLOR, tickfont={"color": SECONDARY_INK}
    )
    fig.update_yaxes(
        gridcolor=GRID_COLOR,
        zeroline=False,
        ticksuffix="%",
        tickfont={"color": SECONDARY_INK},
    )
    fig.update_layout(
        title=title,
        template="plotly_white", hovermode="x unified", height=700,
        margin={"r": 120}, legend={"orientation": "h", "y": -0.08},
        font={"family": "system-ui, -apple-system, Segoe UI, sans-serif", "color": INK},
    )  # fmt: skip
    return fig


def figure_b1_png(paths, path, title=None, shade_from=None):
    """Static version for the LaTeX report, same layout; no title unless one is given."""
    panels = _panels(paths)
    # Drawn at about the width it is printed (a page's text width), so the labels stay legible.
    fig, axes = plt.subplots(2, 2, figsize=(8, 6))
    pair_axes = [axes.flat[k] for k in range(3)]
    for ax in pair_axes[1:]:
        ax.sharey(pair_axes[0])
    pair_series = [s for _, series in panels[:3] for s in series]
    for k, (ax, (panel_title, series)) in enumerate(zip(axes.flat, panels)):
        ax.axhline(0, color=BASELINE_COLOR, linewidth=1)
        if shade_from is not None and series:
            last = max(paths[model].index[-1] for model, _ in series)
            ax.axvspan(shade_from - 0.5, last + 0.5, color=SHADE_COLOR, zorder=0)
        span = _span(paths, pair_series if k < 3 else series)
        ends = [paths[model].values[-1] for model, _ in series]
        for (model, color), offset in zip(series, label_offsets(ends, span)):
            values = paths[model]
            ax.plot(
                values.index,
                values.values,
                color=color,
                linewidth=2,
                label=LABELS[model],
            )
            ax.annotate(
                f"{LABELS[model]} {values.values[-1]:.2f}", (values.index[-1], values.values[-1]),
                xytext=(4, offset), textcoords="offset points", va="center", fontsize=8, color=INK,
            )  # fmt: skip
        ax.set_title(panel_title, fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
        ax.tick_params(colors=SECONDARY_INK, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if series:
            ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.supylabel(
        "Cumulative gain over the benchmark (% of its total squared error)", fontsize=9
    )
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")  # keep the end labels inside
    plt.close(fig)


###############################################################################
## Update: Table C2, the verdict and Figure C2 (Appendix C.5)
###############################################################################

UPDATE_PANEL = "R"
NEW_YEARS_START = 2022


def table_c2(results, update_results, end_year):
    """The Finance 1 row three ways: median R2oos across seeds, one column per way.

    1. Goyal's data (Panel G), 1965-2021: the replication;
    2. our rebuilt data (Panel R), 1965-2021: the effect of rebuilding the data;
    3. our rebuilt data (Panel R), 1965-end_year: the update.
    """
    medians = results.groupby(["panel", "model"])["r2oos"].median()
    update = update_results.groupby("model")["r2oos"].median()
    columns = {
        "Goyal (G), 1965-2021": medians.get("G", pd.Series(dtype=float)),
        "Rebuilt (R), 1965-2021": medians.get("R", pd.Series(dtype=float)),
        f"Rebuilt (R), 1965-{end_year}": update,
    }
    table = pd.DataFrame(
        {"model": list(PAPER_R2OOS), "Paper": list(PAPER_R2OOS.values())}
    )
    for name, values in columns.items():
        table[name] = table["model"].map(values)
    return table


def table_c2_latex(table):
    """LaTeX tabular for the report (booktabs); a dash for models not run yet."""
    names = [c for c in table.columns if c != "model"]
    lines = [
        r"\begin{tabular}{l " + "r " * len(names) + "}",
        r"\toprule",
        " & ".join(["Model", *names]) + r" \\",
        r"\midrule",
    ]
    for _, row in table.iterrows():
        cells = ["--" if pd.isna(row[n]) else _number(row[n]) for n in names]
        lines.append(" & ".join([LATEX_LABELS[row["model"]], *cells]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def verdict_checks(medians):
    """Appendix B.6(3) on median R2oos: each sign as in the paper, and the three rankings.

    Returns (check, outcome) pairs; the outcome is None when a model was not run.
    """
    checks = []
    for model, paper in PAPER_R2OOS.items():
        sign = ">" if paper > 0 else "<"
        value = medians.get(model)
        outcome = (
            None
            if value is None or pd.isna(value)
            else bool((value > 0) == (paper > 0))
        )
        checks.append((f"{LABELS[model]} {sign} 0", outcome))
    for shrinkage, selection in PAIRS:
        a, b = medians.get(shrinkage), medians.get(selection)
        outcome = (
            None if a is None or b is None or pd.isna(a) or pd.isna(b) else bool(a > b)
        )
        checks.append((f"{LABELS[shrinkage]} > {LABELS[selection]}", outcome))
    return checks


def verdict_text(checks, end_year):
    """The one-paragraph verdict of Appendix C.5, written from the checks."""
    passed = [name for name, ok in checks if ok is True]
    failed = [name for name, ok in checks if ok is False]
    missing = [name for name, ok in checks if ok is None]
    tested = len(passed) + len(failed)
    if failed:
        text = (
            f"Over 1965-{end_year} on our rebuilt data, the result did not fully hold up: "
            f"{len(passed)} of {tested} pre-registered checks pass, and these fail: "
            f"{'; '.join(failed)}."
        )
    else:
        text = (
            f"Over 1965-{end_year} on our rebuilt data, the result held up: all {tested} "
            "pre-registered sign and ranking checks pass."
        )
    if missing:
        text += f" Not yet tested (models not run): {'; '.join(missing)}."
    text += (
        f" The {end_year - NEW_YEARS_START + 1} years after 2021 are too few to test on their "
        "own, so we do not read anything into them separately."
    )
    return text


def update_end_year(update_results):
    """The update's last forecast year, which run_update.py stores in every row."""
    years = sorted(update_results["end_year"].unique())
    if len(years) != 1:
        raise ValueError(f"The update's R2oos mixes end years: {years}.")
    return int(years[0])


def main_update(output_dir=OUTPUT_DIR):
    """Table C2 and the verdict, from the committed R2oos (no forecasts needed)."""
    output_dir = Path(output_dir)
    results = load_results()
    update_results = pd.read_csv(files.update_results())
    end_year = update_end_year(update_results)

    table = table_c2(results, update_results, end_year)
    table.to_csv(output_dir / "table_c2.csv", index=False)
    (output_dir / "table_c2.tex").write_text(table_c2_latex(table), encoding="utf-8")
    medians = update_results.groupby("model")["r2oos"].median().to_dict()
    verdict = verdict_text(verdict_checks(medians), end_year)
    (output_dir / "update_verdict.txt").write_text(verdict + "\n", encoding="utf-8")
    # The file keeps "ℓ"; the console gets "l". doit relays a task's output
    # through its own stdout, which on Windows may be cp1252 and cannot encode "ℓ".
    print(verdict.replace("ℓ", "l"))


GAIN_COLUMNS = ["panel", "model", "seed", "year", "cumulative_gain"]


def update_cumulative_gain(update_results, forecasts):
    """Figure C2's lines as a table: each model's cumulative gain by year, under its median seed.

    run_update.py writes it next to the update's R2oos, from the forecasts. Like
    the R2oos it is an aggregate, the numbers Figure C2 plots, so it is
    committed and the figure needs neither the forecasts nor WRDS.
    """
    results = update_results.assign(panel=UPDATE_PANEL)
    paths = figure_b1_paths(results, forecasts, panel=UPDATE_PANEL)
    pieces = [
        path.rename("cumulative_gain").reset_index().assign(
            panel=UPDATE_PANEL, model=model, seed=median_seed(results, UPDATE_PANEL, model)
        )
        for model, path in paths.items()
    ]  # fmt: skip
    return pd.concat(pieces, ignore_index=True)[GAIN_COLUMNS]


def cumulative_gain_paths(gains):
    """Back from the table to Figure B1's paths: model -> cumulative gain by year."""
    paths = {}
    for model in PAPER_R2OOS:
        rows = gains[gains["model"] == model].sort_values("year")
        if len(rows):
            paths[model] = pd.Series(
                rows["cumulative_gain"].to_numpy(),
                index=pd.Index(rows["year"].to_numpy(), name="year"),
            )
    return paths


def check_gains_match(gains, update_results, end_year):
    """Refuse cumulative gains from a different run than the committed R2oos.

    Each model's line must be its median seed's, cover the same consecutive
    years up to the committed end year, and end at that seed's committed R2oos.
    """
    results = update_results.assign(panel=UPDATE_PANEL)
    r2oos = results.set_index(["model", "seed"])["r2oos"]
    problems = []
    if set(gains["model"]) != set(results["model"]):
        problems.append("not the same models")
    first_years = None
    for model, rows in gains.sort_values("year").groupby("model"):
        if model not in set(results["model"]):
            continue
        seed = median_seed(results, UPDATE_PANEL, model)
        years = rows["year"].tolist()
        first_years = first_years or years
        if set(rows["seed"]) != {seed}:
            problems.append(f"{model} is not under its median seed, {seed}")
        if years != first_years or years != list(range(years[0], end_year + 1)):
            problems.append(f"{model} does not cover the years to {end_year}")
        last = rows["cumulative_gain"].iloc[-1]
        if not np.isclose(last, r2oos.loc[(model, seed)], rtol=1e-9, atol=1e-9):
            problems.append(f"{model} does not end at its R2oos")
    if problems:
        raise ValueError(
            f"{files.update_cumulative_gain().name} does not match the committed "
            f"{files.update_results().name}: {'; '.join(problems)}. run_update.py "
            f"writes both: rerun `doit -a run_finance1:{UPDATE_PANEL}` and "
            "`doit -a run_update`."
        )


def main_figure_c2(output_dir=OUTPUT_DIR):
    """Figure C2, from the committed cumulative gains and R2oos (no forecasts needed)."""
    output_dir = Path(output_dir)
    update_results = pd.read_csv(files.update_results())
    end_year = update_end_year(update_results)
    gains = pd.read_csv(files.update_cumulative_gain())
    check_gains_match(gains, update_results, end_year)

    paths = cumulative_gain_paths(gains)
    title = (
        f"Figure C2. Cumulative gain over the prevailing mean, Panel {UPDATE_PANEL}, "
        f"1965-{end_year} (years after 2021 shaded)"
    )
    figure_b1_html(paths, title, NEW_YEARS_START).write_html(
        output_dir / "figure_c2.html", include_plotlyjs="cdn"
    )
    figure_b1_png(paths, output_dir / "figure_c2.png", shade_from=NEW_YEARS_START)


###############################################################################
## Build
###############################################################################


def load_results(panels=files.PANELS):
    """The committed R2oos of the given panels, stacked (one row per panel, model, seed)."""
    return pd.concat(
        [pd.read_csv(files.results(panel)) for panel in panels], ignore_index=True
    )


def load_robustness(panels=files.PANELS):
    """The committed robustness rows of the given panels, stacked (one row per target too)."""
    return pd.concat(
        [pd.read_csv(files.robustness(panel)) for panel in panels], ignore_index=True
    )


def main(output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    results = load_results()
    forecasts = pd.read_parquet(files.forecasts(FIGURE_PANEL))

    table = table_b1(results)
    table.to_csv(output_dir / "table_b1.csv", index=False)
    (output_dir / "table_b1.tex").write_text(table_b1_latex(table), encoding="utf-8")

    table = table_b1_robustness(results, load_robustness())
    table.to_csv(output_dir / "table_b1_robustness.csv", index=False)
    (output_dir / "table_b1_robustness.tex").write_text(
        table_b1_robustness_latex(table), encoding="utf-8"
    )

    paths = figure_b1_paths(results, forecasts)
    figure_b1_html(paths).write_html(
        output_dir / "figure_b1.html", include_plotlyjs="cdn"
    )
    figure_b1_png(paths, output_dir / "figure_b1.png")


if __name__ == "__main__":
    import sys

    # `python finance1_exhibits.py` builds Table B1 / Figure B1;
    # `python finance1_exhibits.py update` builds Table C2 and the verdict;
    # `python finance1_exhibits.py figure_c2` draws Figure C2.
    if "update" in sys.argv[1:]:
        main_update()
    elif "figure_c2" in sys.argv[1:]:
        main_figure_c2()
    else:
        main()
