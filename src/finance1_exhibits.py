"""Table B1 and Figure B1: the Finance 1 replication next to the paper (Appendix B.5).

Reads run_finance1.py's committed results (``finance1_files.py``: the R2oos of
both panels and the Panel G forecasts), so it needs neither the long runs nor
WRDS, and writes, to OUTPUT_DIR:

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
  its median seed, the seed whose R2oos is the median in Table B1.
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


def _cell(median, low, high, n_seeds):
    """'median [low, high]', just the median for a single seed, or a dash if not run."""
    if pd.isna(median):
        return "--"
    if n_seeds == 1:
        return f"{median:.2f}"
    return f"{median:.2f} [{low:.2f}, {high:.2f}]"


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
            " & ".join([LATEX_LABELS[row["model"]], f"{row['paper']:.2f}", *cells])
            + r" \\"
        )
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


def figure_b1_html(paths, panel=FIGURE_PANEL):
    """Interactive 2 x 2 small multiples; the three pair panels share one y scale."""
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
        title=f"Figure B1. Cumulative gain over the prevailing mean, Panel {panel}, 1965-2021",
        template="plotly_white", hovermode="x unified", height=700,
        margin={"r": 120}, legend={"orientation": "h", "y": -0.08},
        font={"family": "system-ui, -apple-system, Segoe UI, sans-serif", "color": INK},
    )  # fmt: skip
    return fig


def figure_b1_png(paths, path, panel=FIGURE_PANEL):
    """Static version for the LaTeX report, same layout."""
    panels = _panels(paths)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    pair_axes = [axes.flat[k] for k in range(3)]
    for ax in pair_axes[1:]:
        ax.sharey(pair_axes[0])
    pair_series = [s for _, series in panels[:3] for s in series]
    for k, (ax, (title, series)) in enumerate(zip(axes.flat, panels)):
        ax.axhline(0, color=BASELINE_COLOR, linewidth=1)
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
        ax.set_title(title, fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
        ax.tick_params(colors=SECONDARY_INK, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if series:
            ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.supylabel(
        "Cumulative gain over the benchmark (% of its total squared error)", fontsize=9
    )
    fig.suptitle(f"Figure B1. Panel {panel}, forecasts 1965-2021", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


###############################################################################
## Build
###############################################################################


def load_results(panels=files.PANELS):
    """The committed R2oos of the given panels, stacked (one row per panel, model, seed)."""
    return pd.concat(
        [pd.read_csv(files.results(panel)) for panel in panels], ignore_index=True
    )


def main(output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    results = load_results()
    forecasts = pd.read_parquet(files.forecasts(FIGURE_PANEL))

    table = table_b1(results)
    table.to_csv(output_dir / "table_b1.csv", index=False)
    (output_dir / "table_b1.tex").write_text(table_b1_latex(table), encoding="utf-8")

    paths = figure_b1_paths(results, forecasts)
    figure_b1_html(paths).write_html(
        output_dir / "figure_b1.html", include_plotlyjs="cdn"
    )
    figure_b1_png(paths, output_dir / "figure_b1.png")


if __name__ == "__main__":
    main()
