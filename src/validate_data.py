"""Data-validation exhibits (Appendix C.3): Table C1 and Figure C1.

Table C1 has one row per predictor or target series of Panel R. For each series
rebuilt from primary sources it reports, against Goyal's version (Panel G), the
correlation, the mean and maximum absolute gap, the date of the largest gap,
and PASS/FAIL against the pre-registered threshold for its source class
(Appendix C.3.1). The thresholds are imported from test_data_validation.py,
where they were frozen, so the table and the tests cannot disagree. b/m, eqis
and dfr are taken from Goyal in both panels (Appendix C.2), so they are listed
as such and not tested.

Figure C1 overlays Panel R and Panel G for d/p, ntis, svar and dfy, with the
difference R - G underneath (Appendix C.3, Exhibits).

Every number in the captions is computed here from the data.

Outputs
-------
- DATA_DIR / table_C1.parquet, figure_C1_data.parquet (ChartBook dataframes)
- OUTPUT_DIR / table_C1.tex (table with caption), figure_C1.png (report),
  figure_C1.html (ChartBook), figure_C1_caption.tex

Run with ``python src/validate_data.py`` (doit task ``validate_data``).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

import build_predictors as bp  # noqa: E402
from settings import config  # noqa: E402
from test_data_validation import (  # noqa: E402
    CORR_MIN_CONSTRUCTED,
    CORR_MIN_PRIMARY,
    CORR_MIN_PROXY,
    RECONCILIATION_CORR_MIN,
    RECONCILIATION_CORR_MIN_ANNUAL_ONLY,
)

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))
DATA_OUTPUTS = ["table_C1.parquet", "figure_C1_data.parquet"]  # in DATA_DIR
REPORT_OUTPUTS = [  # in OUTPUT_DIR
    "table_C1.tex", "figure_C1.png", "figure_C1.html", "figure_C1_caption.tex",
]  # fmt: skip

# Primary source of each rebuilt series in Panel R (Appendix C.2).
SERIES_SOURCES = {
    "d/p": "Shiller D12, CRSP price",
    "d/y": "Shiller D12, CRSP price",
    "e/p": "Shiller E12, CRSP price",
    "d/e": "Shiller D12 and E12",
    "tbl": "FRED TB3MS",
    "dfy": "FRED BAA - AAA",
    "infl": "FRED CPIAUCNS",
    "ret": "CRSP S&P 500 index",
    "rf": "CRSP 30-day T-bill",
    "svar": "CRSP daily S&P 500 returns",
    "ntis": "CRSP NYSE stock file",
    "lty": "FRED long-term Treasury yield (proxy)",
    "ltr": "CRSP 20-year Treasury index (proxy)",
    "tms": "lty - tbl (uses the proxy lty)",
    "ik": "BEA investment and capital stock, via FRED (proxy)",
}
THRESHOLD_CLASSES = {
    CORR_MIN_PRIMARY: "primary",
    CORR_MIN_CONSTRUCTED: "constructed",
    CORR_MIN_PROXY: "proxy",
}
GOYAL_SOURCE = "Goyal, in both panels (not rebuilt)"
TABLE_COLUMNS = [
    "series", "frequency", "source", "class", "threshold", "n",
    "corr", "mean_abs_gap", "max_abs_gap", "date_max_gap", "result",
]  # fmt: skip
# Left out of the report's LaTeX table, kept in the parquet and on the ChartBook page:
# with Source the table is wider than the page, and Class repeats Min. corr. (one
# threshold per class, as the caption states).
LATEX_DROPPED_COLUMNS = ["source", "class"]

FIGURE_SERIES = {
    "d/p": "d/p, log dividend-price ratio",
    "ntis": "ntis, net equity expansion",
    "svar": "svar, stock variance",
    "dfy": "dfy, default yield spread",
}
# Reference palette (dataviz skill), validated for colorblind separation: slots 1
# and 2, as in Figures B1, C3 and C4 (finance1_exhibits.py, extension_exhibits.py).
COLOR_R, COLOR_G = "#257de0", "#f47230"
INK, INK_SECONDARY, INK_MUTED = "#0b0b0b", "#52514e", "#898781"
SURFACE, GRID, BASELINE = "#fcfcfb", "#e1e0d9", "#c3c2b7"


def reconcile(rebuilt, goyal):
    """Correlation and absolute gaps of a rebuilt series against Goyal's, on common dates."""
    both = pd.concat([rebuilt, goyal], axis=1, keys=["R", "G"]).dropna()
    if both.empty:
        raise ValueError(f"No overlapping observations for {rebuilt.name}")
    gap = (both["R"] - both["G"]).abs()
    return {
        "n": len(both),
        "corr": both["R"].corr(both["G"]),
        "mean_abs_gap": gap.mean(),
        "max_abs_gap": gap.max(),
        # No date when the series are identical (idxmax would return the first date).
        "date_max_gap": gap.idxmax() if gap.max() > 0 else pd.NaT,
    }


def build_table_c1(monthly_r, monthly_g, annual_r, annual_g):
    """Table C1: one row per series, PASS/FAIL for the rebuilt ones (Appendix C.3.1)."""
    tested = [(s, t, "monthly") for s, t in RECONCILIATION_CORR_MIN.items()] + [
        (s, t, "annual") for s, t in RECONCILIATION_CORR_MIN_ANNUAL_ONLY.items()
    ]
    rows = []
    for series, threshold, frequency in tested:
        rebuilt, goyal = (
            (monthly_r, monthly_g) if frequency == "monthly" else (annual_r, annual_g)
        )
        stats = reconcile(rebuilt[series], goyal[series])
        rows.append(
            {
                "series": series,
                "frequency": frequency,
                "source": SERIES_SOURCES[series],
                "class": THRESHOLD_CLASSES[threshold],
                "threshold": threshold,
                **stats,
                "result": "PASS" if stats["corr"] >= threshold else "FAIL",
            }
        )
    for series in bp.GOYAL_SOURCED:
        frequency = "monthly" if series in bp.MONTHLY_PREDICTORS else "annual"
        rows.append({"series": series, "frequency": frequency, "source": GOYAL_SOURCE})
    table = pd.DataFrame(rows).reindex(columns=TABLE_COLUMNS)
    table["result"] = table["result"].fillna("from Goyal")
    table["n"] = table["n"].astype("Int64")
    return table


def _tested(table):
    return table[table["result"].isin(["PASS", "FAIL"])]


def _join(items):
    """'a', 'a and b', 'a, b and c'."""
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# The data notebook prints the caption as plain text, so the caption names the
# Finance 1 section in words and table_c1_latex swaps in the report's \ref.
FINANCE1_SECTION_TEXT = "the report's Finance 1 section"
FINANCE1_SECTION_REF = "Section~\\ref{sec:finance1}"


def table_c1_caption(table, start, end):
    """Caption stating the takeaway of Table C1, computed from the table (plain text)."""
    tested = _tested(table)
    failed = tested[tested["result"] == "FAIL"]
    passed = tested[tested["result"] == "PASS"]
    weakest = passed.loc[(passed["corr"] - passed["threshold"]).idxmin()]
    text = (
        f"Reconciliation of Panel R (rebuilt) with Goyal's series (Panel G), "
        f"{start:%Y}-{end:%Y}. {len(passed)} of {len(tested)} rebuilt series pass "
        f"their pre-registered correlation threshold"
    )
    identical = tested.loc[tested["max_abs_gap"] == 0, "series"].tolist()
    if len(failed):
        fails = "; ".join(
            f"{r.series} ({r.corr:.3f} < {r.threshold:.2f})"
            for r in failed.itertuples()
        )
        text += f". Failing: {fails}"
    text += (
        f". The closest pass is {weakest.series} ({weakest['corr']:.3f} against "
        f"{weakest.threshold:.2f})."
    )
    if identical:
        text += (
            f" {_join(identical)} equal Goyal's in every month: his file uses the "
            f"same FRED series, so these rows check units and dates only."
        )
    # Points to the report's own section, not the plan's Table C2 or Appendix C.2.
    text += (
        " OLS amplifies even gaps this small: the Finance 1 results on both panels "
        f"are in {FINANCE1_SECTION_TEXT}."
    )
    text += (
        f" Thresholds: {CORR_MIN_PRIMARY} for Shiller, "
        f"FRED and CRSP-index series, {CORR_MIN_CONSTRUCTED} for series built from "
        f"stock-level or daily data, {CORR_MIN_PROXY} for proxies. b/m, eqis and "
        f"dfr are taken from Goyal in both panels, so they are not tested. Gaps are "
        f"absolute, in each series' units: logs for d/p, d/y, e/p and d/e, decimals "
        f"for the rest."
    )
    return text


def figure_c1_caption(table, start, end):
    """Caption stating the takeaway of Figure C1, computed from Table C1."""
    rows = table.set_index("series").loc[list(FIGURE_SERIES)]
    loosest = rows["corr"].idxmin()
    others = rows.drop(index=loosest)
    return (
        f"Panel R (rebuilt, blue) and Panel G (Goyal, orange), monthly, "
        f"{start:%Y}-{end:%Y}, with the difference R - G below. "
        f"{_join(others.index)} track Goyal closely (correlation at least "
        f"{others['corr'].min():.4f}). {loosest} is the loosest of the four "
        f"(correlation {rows.loc[loosest, 'corr']:.3f}), with its largest gap in "
        f"{rows.loc[loosest, 'date_max_gap']:%B %Y}."
    )


def figure_c1_data(monthly_r, monthly_g):
    """Tidy data behind Figure C1: date, series, panel_R, panel_G, difference."""
    frames = []
    for series in FIGURE_SERIES:
        frame = pd.DataFrame(
            {"panel_R": monthly_r[series], "panel_G": monthly_g[series]}
        )
        frame["difference"] = frame["panel_R"] - frame["panel_G"]
        frames.append(frame.assign(series=series).reset_index())
    columns = ["date", "series", "panel_R", "panel_G", "difference"]
    return pd.concat(frames, ignore_index=True)[columns]


def plot_figure_c1_png(data, path):
    """Static Figure C1 for the report: overlay on top, difference underneath."""
    fig, axes = plt.subplots(
        2, len(FIGURE_SERIES), figsize=(13, 5.6), sharex="col",
        gridspec_kw={"height_ratios": [2, 1]}, facecolor=SURFACE,
    )  # fmt: skip
    for col, (series, title) in enumerate(FIGURE_SERIES.items()):
        d = data[data["series"] == series]
        top, bottom = axes[0, col], axes[1, col]
        top.plot(
            d["date"], d["panel_G"], color=COLOR_G, lw=1.6, label="Panel G (Goyal)"
        )
        top.plot(
            d["date"], d["panel_R"], color=COLOR_R, lw=0.8, label="Panel R (rebuilt)"
        )
        bottom.axhline(0, color=BASELINE, lw=0.8)
        bottom.plot(d["date"], d["difference"], color=INK_SECONDARY, lw=0.7)
        if (d["difference"] == 0).all():
            # Autoscaling a flat zero line would show a meaningless +/-0.04 range.
            bottom.set_yticks([0])
            bottom.text(
                0.5, 0.65, "identical in every month", transform=bottom.transAxes,
                ha="center", color=INK_SECONDARY, fontsize=9,
            )  # fmt: skip
        bottom.xaxis.set_major_locator(mdates.YearLocator(20))
        top.set_title(title, color=INK, fontsize=10, loc="left")
        for ax in (top, bottom):
            ax.set_facecolor(SURFACE)
            ax.grid(color=GRID, lw=0.6)
            ax.tick_params(colors=INK_MUTED, labelsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(BASELINE)
    axes[0, 0].set_ylabel("Level", color=INK_SECONDARY, fontsize=9)
    axes[1, 0].set_ylabel("R - G", color=INK_SECONDARY, fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles[::-1], labels[::-1], loc="upper right", ncol=2, frameon=False,
        fontsize=9, labelcolor=INK_SECONDARY,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_figure_c1_html(data, path):
    """Interactive Figure C1 for ChartBook, with a unified hover per column."""
    fig = make_subplots(
        rows=2, cols=len(FIGURE_SERIES), shared_xaxes="columns",
        row_heights=[0.67, 0.33], vertical_spacing=0.06, horizontal_spacing=0.05,
        subplot_titles=list(FIGURE_SERIES.values()),
    )  # fmt: skip
    for col, series in enumerate(FIGURE_SERIES, start=1):
        d = data[data["series"] == series]
        first = col == 1
        for name, column, color, width in [
            ("Panel G (Goyal)", "panel_G", COLOR_G, 2.5),
            ("Panel R (rebuilt)", "panel_R", COLOR_R, 1.2),
        ]:
            fig.add_trace(
                go.Scatter(
                    x=d["date"], y=d[column], name=name, legendgroup=name,
                    showlegend=first, line={"color": color, "width": width},
                    hovertemplate=f"{series} {name}: %{{y:.4f}}<extra></extra>",
                ),
                row=1, col=col,
            )  # fmt: skip
        fig.add_trace(
            go.Scatter(
                x=d["date"], y=d["difference"], name="R - G", legendgroup="diff",
                showlegend=first, line={"color": INK_SECONDARY, "width": 1},
                hovertemplate=f"{series} R - G: %{{y:.4f}}<extra></extra>",
            ),
            row=2, col=col,
        )  # fmt: skip
    fig.update_layout(
        hovermode="x unified", plot_bgcolor=SURFACE, paper_bgcolor=SURFACE,
        font={"family": "system-ui, -apple-system, Segoe UI, sans-serif",
              "color": INK_SECONDARY, "size": 12},
        legend={"orientation": "h", "y": 1.12, "x": 1, "xanchor": "right"},
        margin={"t": 90, "l": 50, "r": 20, "b": 40}, height=560,
    )  # fmt: skip
    fig.update_xaxes(showgrid=True, gridcolor=GRID, linecolor=BASELINE)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zerolinecolor=BASELINE)
    fig.write_html(path)


def table_c1_latex(table, caption):
    """Table C1 as a LaTeX table with its caption, sized for the report.

    Leaves out LATEX_DROPPED_COLUMNS so the table fits the text width, and rules the
    table with \\hline instead of booktabs, which the report does not load.
    """
    display = table.drop(columns=LATEX_DROPPED_COLUMNS).assign(
        threshold=table["threshold"].map(lambda x: "" if pd.isna(x) else f"{x:.2f}"),
        # int(): Series.map hands floats to the lambda even for an Int64 column.
        n=table["n"].map(lambda x: "" if pd.isna(x) else str(int(x))),
        corr=table["corr"].map(lambda x: "" if pd.isna(x) else f"{x:.4f}"),
        mean_abs_gap=table["mean_abs_gap"].map(
            lambda x: "" if pd.isna(x) else f"{x:.4f}"
        ),
        max_abs_gap=table["max_abs_gap"].map(lambda x: "" if pd.isna(x) else f"{x:.4f}"),
        date_max_gap=table["date_max_gap"].map(
            lambda x: "" if pd.isna(x) else f"{x:%Y-%m}"
        ),
    ).rename(
        columns={
            "series": "Series", "frequency": "Freq.", "threshold": "Min. corr.",
            "n": "N", "corr": "Corr.", "mean_abs_gap": "Mean |gap|",
            "max_abs_gap": "Max |gap|", "date_max_gap": "Largest gap",
            "result": "Result",
        }
    )  # fmt: skip
    latex = display.to_latex(
        index=False, escape=True, caption=caption, label="tab:C1",
        column_format="lllrrrrll", position="htbp",
    )  # fmt: skip
    for rule in ("\\toprule", "\\midrule", "\\bottomrule"):
        latex = latex.replace(rule, "\\hline")
    # In text mode, pdfLaTeX's default font encoding prints | as a dash and < as an
    # inverted exclamation mark; math mode prints both correctly in either engine.
    latex = latex.replace("|gap|", "$|$gap$|$").replace(" < ", " $<$ ")
    latex = latex.replace(FINANCE1_SECTION_TEXT, FINANCE1_SECTION_REF)
    # Smaller type and column padding for the tabular only (the caption keeps its size);
    # both stay inside the table environment.
    return latex.replace(
        "\\begin{tabular}",
        "\\centering\n\\small\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}",
    )


def main(data_dir=DATA_DIR, output_dir=OUTPUT_DIR):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    monthly_r = bp.load_panel("R", "monthly", data_dir)
    monthly_g = bp.load_panel("G", "monthly", data_dir)
    annual_r = bp.load_finance1_panel("R", data_dir)
    annual_g = bp.load_finance1_panel("G", data_dir)
    start, end = monthly_r.index.min(), monthly_r.index.max()

    table = build_table_c1(monthly_r, monthly_g, annual_r, annual_g)
    table.to_parquet(data_dir / "table_C1.parquet", index=False)
    (output_dir / "table_C1.tex").write_text(
        table_c1_latex(table, table_c1_caption(table, start, end)), encoding="utf-8"
    )

    data = figure_c1_data(monthly_r, monthly_g)
    data.to_parquet(data_dir / "figure_C1_data.parquet", index=False)
    plot_figure_c1_png(data, output_dir / "figure_C1.png")
    plot_figure_c1_html(data, output_dir / "figure_C1.html")
    (output_dir / "figure_C1_caption.tex").write_text(
        figure_c1_caption(table, start, end) + "\n", encoding="utf-8"
    )
    return table


if __name__ == "__main__":
    print(main().to_string(index=False))
