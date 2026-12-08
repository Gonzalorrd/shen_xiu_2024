"""Exhibits for the extension: Table C3, Figures C3 and C4, and the numbers the report prints.

Reads the outputs of ``run_extension.py`` (results and diagnostics) and writes,
into OUTPUT_DIR:

- ``table_c3_extension.tex``: out-of-sample R^2 by frequency and model, with the
  Ridge - Lasso gap, its bootstrap band, Diebold-Mariano and Clark-West p-values;
- ``figure_c3_extension.png``: R^2 and the Ridge - Lasso gap against p/n;
- ``figure_c4_extension.png``: how often Lasso keeps no predictor, and Ridge's
  effective penalty, through time;
- ``figure_c3_extension.html``, ``figure_c4_extension.html``: the same two
  figures as interactive charts, for the ChartBook site;
- ``extension_numbers.tex``: every number Section 5 of the report prints, as
  ``\\newcommand`` lines (``write_latex_numbers``), including the verdicts on the
  pre-registered hypotheses H1 and H2.

The verdicts apply the decision rules committed in the README (Extension) before
any result existed; ``h1_verdict`` and ``h2_verdict`` implement them.

Ridge's penalty is reported as lambda / sd(y), where sd(y) is the 1/n standard
deviation of the training target at that forecast origin. glmnet's lambda scales
with sd(y), which differs across frequencies; lambda / sd(y) is the penalty the
fit actually applies (``penalized.py``), so it can be compared across rungs.

Run ``python src/extension_exhibits.py`` (Panel G) or ``... R``.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import run_extension as rx
from build_predictors import FREQUENCIES, PANELS, load_panel
from settings import config
from write_latex_numbers import format_number, write_numbers

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
SIGNIFICANCE = rx.SIGNIFICANCE

RUNG_LABELS = {
    "monthly": "Monthly",
    "quarterly": "Quarterly",
    "semiannual": "Semi-annual",
    "annual": "Annual",
}
# Command-name tokens for the numbers file (letters only, a LaTeX rule).
RUNG_TOKENS = {
    "monthly": "Monthly",
    "quarterly": "Quarterly",
    "semiannual": "Semiannual",
    "annual": "Annual",
}

# Reference palette, light mode (dataviz skill): categorical slots in fixed order,
# recessive grid and axes, text in the text inks rather than series colors.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MODEL_COLORS = {"ridge": SERIES_COLORS[0], "lasso": SERIES_COLORS[1]}
RUNG_COLORS = dict(zip(FREQUENCIES, SERIES_COLORS))
INK, INK_SECONDARY = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"


# ---------------------------------------------------------------------------
# Pre-registered decision rules (README, Extension)
# ---------------------------------------------------------------------------


def h1_verdict(gaps, dm_pvalues, significance=SIGNIFICANCE):
    """H1, Ridge beats Lasso at every frequency.

    Returns (frequencies where it holds, frequencies where it is significant).
    It holds where the median R^2 gap is positive, and is significant where the
    one-sided DM p-value is also below ``significance``.

    >>> h1_verdict([0.01, -0.02, 0.03], [0.01, 0.20, 0.10])
    (2, 1)
    """
    gaps, dm_pvalues = np.asarray(gaps), np.asarray(dm_pvalues)
    holds = gaps > 0
    return int(holds.sum()), int((holds & (dm_pvalues < significance)).sum())


def h2_verdict(gaps_monthly_to_annual):
    """H2, Ridge's advantage narrows as the frequency gets coarser.

    "supported" if the gap falls at every step from monthly to annual,
    "partly supported" if it is only smaller at annual than at monthly,
    and "not supported" otherwise.

    >>> h2_verdict([0.05, 0.03, 0.02, 0.01]), h2_verdict([0.05, 0.06, 0.02, 0.01])
    ('supported', 'partly supported')
    >>> h2_verdict([0.01, 0.06, 0.13, 0.15])
    'not supported'
    """
    gaps = np.asarray(gaps_monthly_to_annual, dtype=float)
    if np.all(np.diff(gaps) < 0):
        return "supported"
    if gaps[-1] < gaps[0]:
        return "partly supported"
    return "not supported"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def load_outputs(panel_name="G", output_dir=OUTPUT_DIR):
    """The results and diagnostics written by ``run_extension.py``."""
    paths = rx.output_paths(panel_name, output_dir)
    return pd.read_parquet(paths["results"]), pd.read_parquet(paths["diagnostics"])


def results_by_rung(results):
    """Results as {model: DataFrame indexed by frequency, monthly to annual}."""
    order = [f for f in FREQUENCIES if f in set(results["freq"])]
    return {
        model: group.set_index("freq").loc[order]
        for model, group in results.groupby("model")
    }


def training_target_sd(panel, freq):
    """1/n standard deviation of the training target at each forecast origin.

    The training window for origin t holds y_s for first_train <= s < t
    (``run_extension.run_expanding_window``, which moves to ``expanding_window.run``
    when the extension switches to the shared engine).
    """
    first_train, _, _ = rx.rung_dates(freq)
    _, y = rx.design_matrices(panel)
    y = y.loc[first_train:]
    return y.expanding().std(ddof=0).shift(1).rename("y_train_sd")


def diagnostics_by_year(diagnostics, panel_name="G"):
    """Calendar-year averages of the diagnostics, comparable across frequencies.

    Adds ``ridge_penalty``: Ridge's lambda-hat divided by sd(y) of its training
    window, the penalty the fit applies.
    """
    parts = []
    for freq, d in diagnostics.groupby("freq"):
        sd = training_target_sd(load_panel(panel_name, freq), freq)
        d = d.set_index("date").join(sd)
        d["ridge_penalty"] = d["ridge_lambda"] / d["y_train_sd"]
        yearly = d.groupby(d.index.year).agg(
            lasso_empty=("lasso_empty", "mean"),
            ridge_penalty=("ridge_penalty", "median"),
        )
        parts.append(yearly.assign(freq=freq))
    out = pd.concat(parts).rename_axis("year").reset_index()
    return out


# ---------------------------------------------------------------------------
# Table C3
# ---------------------------------------------------------------------------


def _pct(x, decimals=2):
    """A decimal as a percentage string with a LaTeX minus sign."""
    return format_number(100 * x, decimals)


def table_c3_latex(results):
    """Table C3 as a LaTeX tabular (booktabs), one row per frequency."""
    by = results_by_rung(results)
    rows = []
    for freq in by["ridge"].index:
        r, l, o, g = (by[m].loc[freq] for m in ["ridge", "lasso", "ols", "ridge_minus_lasso"])
        rows.append(
            " & ".join(
                [
                    f"{RUNG_LABELS[freq]} ($h={FREQUENCIES[freq]}$)",
                    f"{int(r['n_forecasts'])}",
                    format_number(r["p_over_n_first"], 2),
                    _pct(r["r2oos"]),
                    _pct(l["r2oos"]),
                    _pct(o["r2oos"]),
                    f"{_pct(g['r2oos'])} [{_pct(g['r2oos_boot_lo'])}, {_pct(g['r2oos_boot_hi'])}]",
                    f"{format_number(g['dm_stat'], 2)} ({format_number(g['dm_pvalue'], 3)})",
                    format_number(r["cw_pvalue"], 3),
                    format_number(l["cw_pvalue"], 3),
                ]
            )
            + r" \\"
        )
    header = (
        r"\begin{tabular}{lrrrrrcccc}" "\n"
        r"\toprule" "\n"
        r" & & & \multicolumn{3}{c}{$R^2_{oos}$ (\%)} & Ridge $-$ Lasso & DM, Ridge vs.\ Lasso"
        r" & \multicolumn{2}{c}{Clark--West $p$} \\" "\n"
        r"\cmidrule(lr){4-6}\cmidrule(lr){9-10}" "\n"
        r"Frequency & Forecasts & $p/n$ & Ridge & Lasso & OLS & (pp) [90\% band]"
        r" & stat.\ ($p$) & Ridge & Lasso \\" "\n"
        r"\midrule" "\n"
    )  # fmt: skip
    return header + "\n".join(rows) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _style_axes(ax):
    """Recessive grid and axes; secondary ink for ticks and labels."""
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)


def _rung_axis(ax, by_ridge):
    """Log p/n axis with one labelled tick per frequency."""
    x = by_ridge["p_over_n_first"].to_numpy()
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"h={FREQUENCIES[f]}\n{v:.2f}" for f, v in zip(by_ridge.index, x)], fontsize=8
    )
    ax.minorticks_off()
    ax.set_xlim(x.min() / 1.5, x.max() * 1.5)
    ax.set_xlabel("Horizon h (months) and p/n in the first training window", fontsize=8)
    return x


def figure_c3(results, path):
    """R^2 of Ridge and Lasso, and their gap, against p/n, with 90% bootstrap bands."""
    by = results_by_rung(results)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 3.0), dpi=200)
    for ax in (left, right):
        _style_axes(ax)
        ax.axhline(0, color=AXIS, linewidth=1.0, zorder=1)
    x = _rung_axis(left, by["ridge"])
    for model, label in [("ridge", "Ridge"), ("lasso", "Lasso")]:
        d = by[model]
        y = 100 * d["r2oos"].to_numpy()
        err = 100 * np.vstack([d["r2oos"] - d["r2oos_boot_lo"], d["r2oos_boot_hi"] - d["r2oos"]])
        left.errorbar(x, y, yerr=err, color=MODEL_COLORS[model], linewidth=1.5, marker="o",
                      markersize=5, capsize=0, elinewidth=1.0, label=label, zorder=3)  # fmt: skip
        left.annotate(label, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                      va="center", fontsize=8, color=INK)  # fmt: skip
    left.set_ylabel("Out-of-sample $R^2$ (%)", fontsize=8)
    left.set_title("Out-of-sample $R^2$ by frequency", fontsize=9, color=INK, loc="left")
    left.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK_SECONDARY)

    _rung_axis(right, by["ridge"])
    g = by["ridge_minus_lasso"]
    y = 100 * g["r2oos"].to_numpy()
    err = 100 * np.vstack([g["r2oos"] - g["r2oos_boot_lo"], g["r2oos_boot_hi"] - g["r2oos"]])
    right.errorbar(x, y, yerr=err, color=MODEL_COLORS["ridge"], linewidth=1.5, marker="o",
                   markersize=5, capsize=0, elinewidth=1.0, zorder=3)  # fmt: skip
    right.set_ylabel("Ridge $-$ Lasso, $R^2$ gap (pp)", fontsize=8)
    right.set_title("Ridge $-$ Lasso", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_c4(yearly, path):
    """Lasso keeping no predictor, and Ridge's effective penalty, by year and frequency."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 3.0), dpi=200)
    for ax in (left, right):
        _style_axes(ax)
    for freq in [f for f in FREQUENCIES if f in set(yearly["freq"])]:
        d = yearly[yearly["freq"] == freq]
        style = {"color": RUNG_COLORS[freq], "linewidth": 1.5, "label": RUNG_LABELS[freq]}
        left.plot(d["year"], 100 * d["lasso_empty"], **style)
        right.plot(d["year"], d["ridge_penalty"], **style)
    left.set_ylabel("Forecasts where Lasso keeps\nno predictor (% of seeds)", fontsize=8)
    left.set_title("Lasso keeps no predictor", fontsize=9, color=INK, loc="left")
    left.set_ylim(bottom=0)
    right.set_yscale("log")
    right.set_ylabel(r"Ridge penalty $\hat\lambda$ / sd($y$), median", fontsize=8)
    right.set_title("Ridge's effective penalty", fontsize=9, color=INK, loc="left")
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False,
               fontsize=8, labelcolor=INK_SECONDARY)  # fmt: skip
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Interactive charts for the ChartBook site (same data as Figures C3 and C4)
# ---------------------------------------------------------------------------

PLOTLY_LAYOUT = {
    "template": "simple_white",
    "font": {"family": "system-ui, sans-serif", "size": 12, "color": INK_SECONDARY},
    "hovermode": "closest",
    "legend": {"orientation": "h", "y": -0.25, "x": 0.5, "xanchor": "center"},
    "margin": {"l": 60, "r": 20, "t": 60, "b": 90},
}


def _plotly_axes(fig):
    """Recessive grid and axes, as in the PNG figures."""
    fig.update_xaxes(showgrid=False, linecolor=AXIS, tickcolor=AXIS)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, linecolor=AXIS, tickcolor=AXIS,
                     zeroline=True, zerolinecolor=AXIS)  # fmt: skip


def chart_c3_html(results, path):
    """Figure C3 as an interactive chart: R^2 by frequency, and the Ridge - Lasso gap."""
    from plotly.subplots import make_subplots

    by = results_by_rung(results)
    labels = [f"{RUNG_LABELS[f]} (h={FREQUENCIES[f]}, p/n={v:.2f})"
              for f, v in by["ridge"]["p_over_n_first"].items()]  # fmt: skip
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12, subplot_titles=(
        "Out-of-sample R² (%) by frequency", "Ridge − Lasso, R² gap (pp)"))  # fmt: skip
    series = [("ridge", "Ridge", 1), ("lasso", "Lasso", 1), ("ridge_minus_lasso", "Ridge − Lasso", 2)]
    for model, name, col in series:
        d = by[model]
        color = MODEL_COLORS.get(model, MODEL_COLORS["ridge"])
        fig.add_scatter(
            x=labels, y=100 * d["r2oos"], name=name, row=1, col=col,
            mode="lines+markers", line={"color": color, "width": 2},
            marker={"size": 9, "color": color, "line": {"color": "white", "width": 2}},
            error_y={"type": "data", "symmetric": False, "color": color, "thickness": 1.5,
                     "array": 100 * (d["r2oos_boot_hi"] - d["r2oos"]),
                     "arrayminus": 100 * (d["r2oos"] - d["r2oos_boot_lo"])},
            customdata=100 * d[["r2oos_boot_lo", "r2oos_boot_hi"]].to_numpy(),
            hovertemplate=f"<b>{name}</b><br>%{{x}}<br>%{{y:.2f}}"
            " (90% band %{customdata[0]:.2f} to %{customdata[1]:.2f})<extra></extra>",
            showlegend=col == 1,
        )  # fmt: skip
    fig.update_layout(**PLOTLY_LAYOUT, height=460)
    _plotly_axes(fig)
    fig.write_html(path, include_plotlyjs="cdn")


def chart_c4_html(yearly, path):
    """Figure C4 as an interactive chart: Lasso keeping no predictor, and Ridge's penalty."""
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12, subplot_titles=(
        "Lasso keeps no predictor (% of seeds)", "Ridge penalty λ̂ / sd(y), median"))  # fmt: skip
    for freq in [f for f in FREQUENCIES if f in set(yearly["freq"])]:
        d = yearly[yearly["freq"] == freq]
        line = {"color": RUNG_COLORS[freq], "width": 2}
        name = RUNG_LABELS[freq]
        fig.add_scatter(x=d["year"], y=100 * d["lasso_empty"], name=name, line=line, row=1,
                        col=1, legendgroup=name,
                        hovertemplate=f"<b>{name}</b> %{{x}}: %{{y:.0f}}%<extra></extra>")  # fmt: skip
        fig.add_scatter(x=d["year"], y=d["ridge_penalty"], name=name, line=line, row=1,
                        col=2, legendgroup=name, showlegend=False,
                        hovertemplate=f"<b>{name}</b> %{{x}}: %{{y:.3f}}<extra></extra>")  # fmt: skip
    fig.update_yaxes(type="log", row=1, col=2)
    fig.update_layout(**{**PLOTLY_LAYOUT, "hovermode": "x unified"}, height=460)
    _plotly_axes(fig)
    fig.write_html(path, include_plotlyjs="cdn")


# ---------------------------------------------------------------------------
# Numbers for the report
# ---------------------------------------------------------------------------


def panel_prefix(panel_name):
    """Prefix of the numbers' names: ``ext`` for Panel G, ``extPanelR`` for Panel R.

    The report loads both numbers files, so the two panels need different names.
    """
    return "ext" if panel_name == "G" else f"extPanel{panel_name}"


def with_prefix(numbers, prefix):
    """Rename ``ext...`` keys to ``<prefix>...``."""
    return {prefix + name.removeprefix("ext"): value for name, value in numbers.items()}


def report_numbers(results, yearly, diagnostics):
    """Every number Section 5 prints, as {command name: formatted string}."""
    by = results_by_rung(results)
    gaps = by["ridge_minus_lasso"]["r2oos"].to_numpy()
    holds, significant = h1_verdict(gaps, by["ridge_minus_lasso"]["dm_pvalue"])
    numbers = {
        "extSeeds": format_number(rx.N_SEEDS, 0),
        "extFolds": format_number(10, 0),
        "extPredictors": format_number(len(rx.EXTENSION_PREDICTORS), 0),
        "extFirstTrainYear": format_number(rx.FIRST_TRAIN_YEAR, 0),
        "extFirstForecastYear": format_number(rx.FIRST_FORECAST_YEAR, 0),
        "extLastForecastYear": format_number(pd.Timestamp(by["ridge"]["last_forecast"].max()).year, 0),
        "extBootDraws": format_number(rx.N_BOOT, 0),
        "extRungs": format_number(len(gaps), 0),
        "extHOneHolds": format_number(holds, 0),
        "extHOneSignificant": format_number(significant, 0),
        "extHTwoVerdict": h2_verdict(gaps),
        "extRidgeBeatsMean": format_number(int((by["ridge"]["r2oos"] > 0).sum()), 0),
    }
    for freq in by["ridge"].index:
        t = RUNG_TOKENS[freq]
        r, l, g = by["ridge"].loc[freq], by["lasso"].loc[freq], by["ridge_minus_lasso"].loc[freq]
        y = yearly[yearly["freq"] == freq]
        d = diagnostics[diagnostics["freq"] == freq]
        numbers.update(
            {
                f"extForecasts{t}": format_number(r["n_forecasts"], 0),
                f"extFirstWindow{t}": format_number(r["n_train_first"], 0),
                f"extPOverN{t}": format_number(r["p_over_n_first"], 2),
                f"extRidge{t}": _pct(r["r2oos"]),
                f"extLasso{t}": _pct(l["r2oos"]),
                f"extGap{t}": _pct(g["r2oos"]),
                f"extGapLo{t}": _pct(g["r2oos_boot_lo"]),
                f"extGapHi{t}": _pct(g["r2oos_boot_hi"]),
                f"extDmP{t}": format_number(g["dm_pvalue"], 3),
                f"extSeedsRidgeBetter{t}": format_number(100 * g["share_seeds_ridge_better"], 0),
                f"extLassoEmpty{t}": format_number(100 * y["lasso_empty"].mean(), 1),
                f"extRidgePenalty{t}": format_number(y["ridge_penalty"].median(), 2),
                f"extRidgeFloor{t}": format_number(100 * d["ridge_floor"].mean(), 1),
            }
        )
    return numbers


def main(panel_name="G"):
    """Write Table C3, Figures C3 and C4, and the extension's numbers file."""
    results, diagnostics = load_outputs(panel_name)
    yearly = diagnostics_by_year(diagnostics, panel_name)
    suffix = "" if panel_name == "G" else f"_{panel_name}"
    (OUTPUT_DIR / f"table_c3_extension{suffix}.tex").write_text(table_c3_latex(results))
    figure_c3(results, OUTPUT_DIR / f"figure_c3_extension{suffix}.png")
    figure_c4(yearly, OUTPUT_DIR / f"figure_c4_extension{suffix}.png")
    chart_c3_html(results, OUTPUT_DIR / f"figure_c3_extension{suffix}.html")
    chart_c4_html(yearly, OUTPUT_DIR / f"figure_c4_extension{suffix}.html")
    numbers = with_prefix(report_numbers(results, yearly, diagnostics), panel_prefix(panel_name))
    write_numbers(OUTPUT_DIR / f"extension_numbers{suffix}.tex", numbers)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in PANELS else "G")
