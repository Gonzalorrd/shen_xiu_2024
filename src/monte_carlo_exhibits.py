"""Shared code for Figure A1 and Table A1: our replication of Figure 5 and Table 1.

Both exhibits are rebuilt from the raw draws saved by ``run_monte_carlo.py`` or
``run_monte_carlo_glmnet.py`` (one row per panel, method and replication), so nothing is
re-simulated and no number is typed by hand. The paper's Table 1 values and the frozen
tolerances are imported from ``test_monte_carlo_tolerances.py``, the one place where
they are defined, so the table marks a gap with exactly the rule fixed before the run.

Naming: "Figure A1" and "Table A1" are the names in OUR report's appendix. They are
not the paper's own Figure A1 / Table A1 (fixed-lambda Ridge, alternative DGPs).
"""

import matplotlib

matplotlib.use("Agg")  # write files only; no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from test_monte_carlo_tolerances import (
    PAPER_TABLE_1,
    quartile_tolerance,
    summarize_deltas,
    zero_count_tolerance,
)
from write_latex_numbers import format_number

METHODS = ("ridge", "lasso")
STATISTICS = ("Q1", "Q2", "Q3", "#Zero")
# Same axes as the paper's Figure 5.
X_LIMITS = (-2.0, 2.0)
Y_LIMITS = (0.0, 2.0)
N_BINS = 40
METHOD_COLORS = {"ridge": "#1f77b4", "lasso": "#d95f02"}


def load_draws(path):
    """Read the raw Monte Carlo draws saved by the run scripts."""
    return pd.read_parquet(path)


def comparison_table(draws):
    """Our Table 1 next to the paper's, in long form.

    One row per (q, R2, method, statistic) with our value, the paper's, the difference,
    the frozen tolerance and whether the gap is within it.
    """
    rows = []
    for (q, r2), paper_methods in PAPER_TABLE_1.items():
        for method in METHODS:
            group = draws[
                (draws["q"] == q) & (draws["r2"] == r2) & (draws["method"] == method)
            ]
            ours = summarize_deltas(
                group["delta"].to_numpy(), group["selected_first_lambda"].to_numpy()
            )
            paper = paper_methods[method]
            for i, statistic in enumerate(STATISTICS):
                if statistic == "#Zero":
                    tolerance = zero_count_tolerance(method, paper[i])
                else:
                    tolerance = quartile_tolerance(method, i, r2)
                rows.append(
                    {
                        "q": q,
                        "r2": r2,
                        "method": method,
                        "statistic": statistic,
                        "ours": float(ours[i]),
                        "paper": float(paper[i]),
                        "difference": float(ours[i] - paper[i]),
                        "tolerance": float(tolerance),
                        "within_tolerance": bool(abs(ours[i] - paper[i]) <= tolerance),
                    }
                )
    return pd.DataFrame(rows)


def _format_cell(row):
    """'ours [paper]' for one statistic, with * when the gap exceeds the tolerance."""
    digits = 0 if row["statistic"] == "#Zero" else 3
    mark = "" if row["within_tolerance"] else "*"
    ours = format_number(row["ours"], digits)
    paper = format_number(row["paper"], digits)
    return f"{ours}{mark} [{paper}]"


def table_to_latex(table):
    """LaTeX tabular of ``comparison_table``: one row per panel and method.

    Only the tabular, with no float, caption or label: the report wraps it in its own
    table environment so the caption can say what to take away and use generated numbers.
    """
    wide = {}
    for row in table.to_dict("records"):
        key = (row["q"], row["r2"], row["method"])
        wide.setdefault(key, {})[row["statistic"]] = _format_cell(row)
    lines = [
        r"\begin{tabular}{lllllll}",
        r"\hline",
        r"$q$ & $R^2$ & Method & Q1 & Q2 & Q3 & \#Zero \\",
        r"\hline",
    ]
    for (q, r2, method), cells in wide.items():
        values = " & ".join(cells[s] for s in STATISTICS)
        lines.append(rf"{q} & {r2:.0%} & {method.capitalize()} & {values} \\".replace("%", r"\%"))
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def make_figure(draws, path, title=None):
    """Figure 5 replication: histograms of Delta, Ridge on top and Lasso below."""
    panels = list(PAPER_TABLE_1)
    fig, axes = plt.subplots(
        2, len(panels), figsize=(11, 6), sharex=True, sharey=True, constrained_layout=True
    )
    edges = np.linspace(*X_LIMITS, N_BINS + 1)
    for row_index, method in enumerate(METHODS):
        for col_index, (q, r2) in enumerate(panels):
            ax = axes[row_index, col_index]
            deltas = draws[
                (draws["q"] == q) & (draws["r2"] == r2) & (draws["method"] == method)
            ]["delta"].to_numpy()
            # Density relative to ALL draws, so draws outside the axes are not rescaled away.
            weights = np.full(len(deltas), 1.0 / (len(deltas) * np.diff(edges)[0]))
            ax.hist(deltas, bins=edges, weights=weights, color=METHOD_COLORS[method], alpha=0.85)
            ax.axvline(0.0, color="black", linestyle="--", linewidth=1)
            ax.set_xlim(*X_LIMITS)
            ax.set_ylim(*Y_LIMITS)
            if row_index == 0:
                ax.set_title(rf"$R^2$ = {r2:.0%}, $q$ = {q}")
            if col_index == 0:
                ax.set_ylabel(f"{method.capitalize()}\ndensity")
            if row_index == 1:
                ax.set_xlabel(r"relative prediction error $\Delta$")
    if title:
        fig.suptitle(title)
    fig.savefig(path, dpi=200)
    plt.close(fig)
