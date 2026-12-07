"""Write every in-text number of the Monte Carlo section of the report as LaTeX commands.

Reads the raw draws of each run that exists (glmnet and Python), compares them with the
paper's Table 1 through ``monte_carlo_exhibits.comparison_table``, and writes
``OUTPUT_DIR / "monte_carlo_numbers.tex"`` with write_latex_numbers.

Command names (letters only), built from these parts:
    run     Glmnet | Python
    method  Ridge | Lasso
    panel   A = (q 0.2, R2 5%)   B = (q 0.8, R2 5%)   C = (q 0.2, R2 50%)
    stat    QOne | QTwo | QThree | Zero

    mc<Run><Method><Panel><Stat>        our value
    mc<Run><Method><Panel><Stat>Diff    ours minus the paper's
    mcPaper<Method><Panel><Stat>        the paper's value (Table 1)
    mc<Run>CellsWithin / CellsOutside / CellsTotal
                                        cells inside / outside the tolerance fixed
                                        before the run
    mc<Run>OutsideList                  the cells outside the tolerance, as a sentence
                                        fragment ("none" if there are none)
    mcDrawsTotal, mcFirstLambdaAgreement
                                        draws compared between the two runs, and the
                                        percentage in which both runs agree on whether
                                        cross-validation picks the first lambda (only
                                        when both runs exist)
    mcAlphaStarRealized, mcAlphaStarNominal
                                        Theorem 2's limit alpha* at the optimal fixed
                                        Ridge tuning: with the constants of our design,
                                        and the paper's nominal -theta2
    mcAlphaStarMean<A|B|C>              mean of Delta of that Ridge in each panel
    mcAlphaStarGap<A|B>                 each weak-signal panel's mean minus alpha* (realized)
    mcAlphaStarSEs<A|B>                 that gap in standard errors of the mean
                                        (from alpha_star_diagnostic.csv, if it exists)
    mcQ<Panel>, mcRSq<Panel>            q and R^2 (as "5\\%") of each panel
    mcReplications, mcFolds, mcSeed, mcNObs, mcNFeatures, mcQuartileTol, ...
                                        constants of the design and the tolerances

The report prints them with \\stat{name}, so its text stays true if results change.
From the project root:  python src/make_monte_carlo_numbers.py
"""

import pandas as pd

import monte_carlo_exhibits as exhibits
import run_monte_carlo as rmc
import simulate_dgp
import test_monte_carlo_tolerances as tolerances
from alpha_star_diagnostic import OUTPUT_PATH as ALPHA_STAR_PATH
from settings import MC_SEED, config
from test_monte_carlo_tolerances import DELTAS_PATHS
from write_latex_numbers import format_number, format_percent, latex_text, write_numbers

OUTPUT_DIR = config("OUTPUT_DIR")
OUTPUT_FILE = OUTPUT_DIR / "monte_carlo_numbers.tex"

RUN_NAMES = {"glmnet": "Glmnet", "python": "Python"}
# Panels in the order of the paper's Table 1, keyed by (q, R2).
PANEL_LETTERS = {panel: letter for panel, letter in zip(tolerances.PAPER_TABLE_1, "ABC")}
STAT_NAMES = {"Q1": "QOne", "Q2": "QTwo", "Q3": "QThree", "#Zero": "Zero"}
DECIMALS = {"Q1": 3, "Q2": 3, "Q3": 3, "#Zero": 0}


def describe_cell(row):
    """A cell outside the tolerance, as text: 'Lasso Q1 at $q = 0.2$, $R^2 = 5\\%$'."""
    statistic = "\\#Zero" if row["statistic"] == "#Zero" else row["statistic"]
    r2 = f"{row['r2'] * 100:g}\\%"
    return f"{row['method'].capitalize()} {statistic} at $q = {row['q']:g}$, $R^2 = {r2}$"


def numbers_for_run(run_name, table):
    """Commands for one run, from its comparison table."""
    numbers = {}
    for row in table.to_dict("records"):
        panel = PANEL_LETTERS[(row["q"], row["r2"])]
        stat = STAT_NAMES[row["statistic"]]
        method = row["method"].capitalize()
        decimals = DECIMALS[row["statistic"]]
        numbers[f"mc{run_name}{method}{panel}{stat}"] = format_number(row["ours"], decimals)
        numbers[f"mc{run_name}{method}{panel}{stat}Diff"] = format_number(row["difference"], decimals)
        numbers[f"mcPaper{method}{panel}{stat}"] = format_number(row["paper"], decimals)
    outside = table[~table["within_tolerance"]]
    numbers[f"mc{run_name}CellsTotal"] = format_number(len(table), 0)
    numbers[f"mc{run_name}CellsOutside"] = format_number(len(outside), 0)
    numbers[f"mc{run_name}CellsWithin"] = format_number(len(table) - len(outside), 0)
    numbers[f"mc{run_name}OutsideList"] = latex_text(
        "; ".join(describe_cell(row) for row in outside.to_dict("records")) or "none"
    )
    return numbers


def agreement_numbers(glmnet_draws, python_draws):
    """How often the two runs agree on picking the first lambda, draw by draw.

    Both runs simulate the same data and folds, so rows match on (R2, q, method,
    replication); anything else is an error, not a comparison.
    """
    key = ["r2", "q", "method", "replication"]
    glmnet = glmnet_draws.set_index(key).sort_index()
    python = python_draws.set_index(key).sort_index()
    if not glmnet.index.equals(python.index):
        raise ValueError("the two runs do not have the same draws, so they cannot be compared")
    share = (glmnet["selected_first_lambda"] == python["selected_first_lambda"]).mean()
    return {
        "mcDrawsTotal": format_number(len(glmnet), 0),
        "mcFirstLambdaAgreement": format_number(100 * share, 1),
    }


def alpha_star_numbers(summary):
    """Numbers of the theory check, from the summary that alpha_star_diagnostic writes.

    ``summary`` has one row per panel in the order A, B, C; alpha* is only filled in the
    weak-signal panels (``weak_signal``), so the gap and its size in standard errors exist for panels A and B only.
    """
    if len(summary) != len(PANEL_LETTERS):
        raise ValueError(f"expected one row per panel, got {len(summary)} rows")
    weak = summary[summary["weak_signal"].astype(bool)]
    realized = weak["alpha_star_realized"].unique()
    nominal = weak["alpha_star_nominal"].unique()
    if len(realized) != 1 or len(nominal) != 1:
        raise ValueError("alpha* must be one value shared by the weak-signal panels")
    numbers = {
        "mcAlphaStarRealized": format_number(realized[0], 3),
        "mcAlphaStarNominal": format_number(nominal[0], 3),
    }
    for letter, row in zip(PANEL_LETTERS.values(), summary.itertuples()):
        numbers[f"mcAlphaStarMean{letter}"] = format_number(row.mean, 3)
        if row.weak_signal:
            gap = row.mean - realized[0]
            numbers[f"mcAlphaStarGap{letter}"] = format_number(gap, 2)
            numbers[f"mcAlphaStarSEs{letter}"] = format_number(gap / row.mean_se, 0)
    return numbers


def design_constants():
    """Constants of the design and the tolerances fixed before the run."""
    panels = {}
    for (q, r2), letter in PANEL_LETTERS.items():
        panels[f"mcQ{letter}"] = format_number(q, 1)
        panels[f"mcRSq{letter}"] = format_percent(r2)
    return {
        **panels,
        "mcReplications": format_number(rmc.N_REPLICATIONS, 0),
        "mcFolds": format_number(rmc.N_FOLDS, 0),
        "mcSeed": format_number(MC_SEED, 0),
        "mcNObs": format_number(simulate_dgp.N_OBS, 0),
        "mcNFeatures": format_number(simulate_dgp.N_FEATURES, 0),
        "mcQuartileTol": format_number(tolerances.QUARTILE_TOL, 2),
        "mcLassoQThreeTol": format_number(tolerances.LASSO_Q3_WEAK_SIGNAL_TOL, 2),
        "mcZeroTolLasso": format_number(tolerances.ZERO_COUNT_TOL["lasso"], 0),
        "mcZeroTolRidge": format_number(tolerances.ZERO_COUNT_TOL["ridge"], 0),
        "mcZeroTolFloor": format_number(tolerances.ZERO_COUNT_TOL_FLOOR, 0),
    }


def main():
    """Write the numbers file for every run whose draws exist."""
    numbers = design_constants()
    draws = {}
    for run, path in DELTAS_PATHS.items():
        if not path.exists():
            print(f"skipping {run}: {path} not found")
            continue
        draws[run] = exhibits.load_draws(path)
        table = exhibits.comparison_table(draws[run])
        numbers.update(numbers_for_run(RUN_NAMES[run], table))
    if len(draws) == len(DELTAS_PATHS):
        numbers.update(agreement_numbers(draws["glmnet"], draws["python"]))
    if ALPHA_STAR_PATH.exists():
        numbers.update(alpha_star_numbers(pd.read_csv(ALPHA_STAR_PATH)))
    else:
        print(f"skipping the alpha* check: {ALPHA_STAR_PATH} not found")
    write_numbers(OUTPUT_FILE, numbers)
    print(f"wrote {len(numbers)} commands to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
