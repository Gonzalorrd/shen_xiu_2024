"""Every number that Section 3 of the report prints (Finance 1 and the update).

Writes ``finance1_numbers.tex`` to OUTPUT_DIR: one LaTeX command per number,
named ``fin...``, through write_latex_numbers.py. It reads the outputs of
run_finance1.py and run_update.py and reuses finance1_exhibits.py, so its
numbers are the ones in Tables B1 and C2 and in the robustness table.

Section 3 also states some results in words: which tests fail, which model
falls below the benchmark on the rebuilt data, what the figures show. The
``*_numbers`` functions recheck each of those statements against the results.
How many no longer hold is written as ``finStaleClaims``, the report puts a
warning at the top of Section 3 when it is not zero, and the statements are
printed. A rerun with different results therefore cannot leave the text
silently wrong.

Usage (doit runs it after the Finance 1 exhibits and the update)::

    python src/finance1_numbers.py
"""

import itertools
import math
from pathlib import Path

import pandas as pd

import build_predictors as bp
import finance1_exhibits as fx
import models
import run_finance1 as rf
from settings import config
from write_latex_numbers import format_number, write_numbers

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
NUMBERS_FILE = "finance1_numbers.tex"

## Appendix B.6's tolerances, copied from test_finance1.py, where they were
## frozen before any result existed; a test checks that the copies match.
OLS_ANCHOR_TOL = 2.0
MEDIAN_ABS_TOL = {
    "Ridge": 1.0,
    "RF": 1.5,
    "NN_l2": 1.5,
    "Lasso": 5.0,
    "GBRT": 5.0,
    "NN_l1": 5.0,
}
REPLICATION_PANEL = "G"
PANELS = ("G", "R")

## How each model is written inside a command name (LaTeX allows letters only).
TOKENS = {
    "Ridge": "Ridge",
    "Lasso": "Lasso",
    "OLS": "Ols",
    "RF": "Rf",
    "GBRT": "Gbrt",
    "NN_l2": "NnTwo",
    "NN_l1": "NnOne",
}


def _int(value):
    return format_number(int(value), 0)


def _r2(value):
    """An R2oos (or a difference of two), in percent, as the tables print it."""
    return format_number(float(value), 2)


###############################################################################
## The pre-registered tests of Appendix B.6
###############################################################################


def b6_tests(results, panel=REPLICATION_PANEL):
    """Outcome of each replication test in test_finance1.py, on one panel.

    The rules are the tests': the OLS anchor; the seed band (the paper's value
    inside our 5-95% band, or within the tolerance of our median); the seven
    signs; the three rankings. Returns {kind: {test: passed}}.
    """
    summary = fx.seed_summary(results[results["panel"] == panel]).set_index("model")
    checks = fx.verdict_checks(summary["median"].to_dict())
    n_signs = len(fx.PAPER_R2OOS)  # verdict_checks lists the signs, then the rankings
    band = {}
    for model, tolerance in MEDIAN_ABS_TOL.items():
        row, paper = summary.loc[model], fx.PAPER_R2OOS[model]
        inside = row["low"] <= paper <= row["high"]
        near = abs(row["median"] - paper) <= tolerance
        band[f"{fx.LABELS[model]} seed band"] = bool(inside or near)
    ols_gap = abs(summary.loc["OLS", "median"] - fx.PAPER_R2OOS["OLS"])
    return {
        "anchor": {"OLS anchor": bool(ols_gap <= OLS_ANCHOR_TOL)},
        "band": band,
        "signs": dict(checks[:n_signs]),
        "pairs": dict(checks[n_signs:]),
    }


###############################################################################
## Numbers and statements, one function per part of Section 3
###############################################################################


def design_numbers(results, robustness, forecasts):
    """The sample, the seeds, the models' settings and the tolerances."""
    first, start, end = (
        int(year) for year in (rf.FIRST_TRAIN, rf.FORECAST_START, rf.REPLICATION_END)
    )
    ols = forecasts[
        (forecasts["panel"] == REPLICATION_PANEL) & (forecasts["model"] == "OLS")
    ]
    stochastic = results[results["model"] != "OLS"]
    seeds = stochastic.groupby(["panel", "model"])["seed"].nunique()
    robust = robustness[robustness["model"] != "OLS"]
    robust_seeds = robust.groupby(["panel", "target", "model"])["seed"].nunique()
    numbers = {
        "finFirstTrain": _int(first),
        "finForecastStart": _int(start),
        "finForecastEnd": _int(end),
        "finNObs": _int(end - first + 1),
        "finFirstWindow": _int(start - first),
        "finNForecasts": _int(ols["date"].nunique()),
        "finNPredictors": _int(len(bp.FINANCE1_PREDICTORS)),
        "finNSeeds": _int(seeds.max()),
        "finRobustSeeds": _int(robust_seeds.max()),
        "finRobustTargets": _int(robustness["target"].nunique()),
        "finCvFolds": _int(models.CV_FOLDS),
        "finRfTrees": _int(models.RF_N_TREES),
        "finRfCvTrees": _int(models.RF_CV_TREES),
        "finNnHidden": _int(models.NN_HIDDEN),
        "finNnBatch": _int(models.NN_BATCH_SIZE),
        "finNnLambdas": _int(len(models.NN_LOG_LAMBDAS)),
        "finBandLow": _int(round(100 * fx.BAND_QUANTILES[0])),
        "finBandHigh": _int(round(100 * fx.BAND_QUANTILES[1])),
        "finTolOls": format_number(OLS_ANCHOR_TOL, 1),
        "finTolRidge": format_number(MEDIAN_ABS_TOL["Ridge"], 1),
        "finTolRfNnTwo": format_number(MEDIAN_ABS_TOL["RF"], 1),
        "finTolSparse": format_number(MEDIAN_ABS_TOL["Lasso"], 1),
    }
    tol = MEDIAN_ABS_TOL
    lams = models.NN_LOG_LAMBDAS
    claims = {
        "Every stochastic model ran under the same number of seeds": (
            seeds.min() == seeds.max()
        ),
        "Every robustness row ran under the same number of seeds": (
            robust_seeds.min() == robust_seeds.max()
        ),
        "RF and NN(l2) share one tolerance; Lasso, GBRT and NN(l1) share another": (
            tol["RF"] == tol["NN_l2"] and tol["Lasso"] == tol["GBRT"] == tol["NN_l1"]
        ),
        "The forest searches depth {1, 5, 20}, features {1, 8, 15}, share {0.05, 0.3, 1}": (
            models.RF_GRID
            == {
                "max_depth": (1, 5, 20),
                "max_features": (1, 8, 15),
                "sample_share": (0.05, 0.3, 1.0),
            }
        ),
        "GBRT searches depth 1-5, 1-10 trees and Table B2's seven learning rates": (
            models.GBRT_GRID
            == {
                "max_depth": (1, 2, 3, 4, 5),
                "learning_rate": (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0),
                "max_trees": 10,
            }
        ),
        "The networks use Table B2's (lr, epochs) pairs and log(lambda) in [-2, 1]": (
            models.NN_L2_GRID["lr_epochs"] == ((0.1, 5), (0.01, 50), (0.0025, 200))
            and models.NN_L1_GRID["lr_epochs"] == ((0.4, 1), (0.08, 5), (0.02, 20))
            and (models.NN_LOG_LAMBDAS[0], models.NN_LOG_LAMBDAS[-1]) == (-2.0, 1.0)
        ),
        "Halving the l2 penalty moves log(lambda) by more than our grid's spacing": (
            math.log(2) > max(b - a for a, b in itertools.pairwise(lams))
        ),
    }
    return numbers, claims


def replication_numbers(results, forecasts):
    """Table B1, the B.6 tests on Panel G, and what Figure B1 shows."""
    summary = fx.seed_summary(results).set_index(["panel", "model"])
    numbers = {}
    for model, paper in fx.PAPER_R2OOS.items():
        token = TOKENS[model]
        numbers[f"finPaper{token}"] = _r2(paper)
        for panel in PANELS:
            row = summary.loc[(panel, model)]
            numbers[f"fin{token}{panel}"] = _r2(row["median"])
            if model != "OLS":
                numbers[f"fin{token}{panel}Low"] = _r2(row["low"])
                numbers[f"fin{token}{panel}High"] = _r2(row["high"])
        gap = summary.loc[(REPLICATION_PANEL, model), "median"] - paper
        numbers[f"fin{token}Gap"] = _r2(abs(gap))
    g = results[results["panel"] == REPLICATION_PANEL]
    for model in ("Ridge", "RF", "NN_l2"):
        values = g.loc[g["model"] == model, "r2oos"]
        reached = (values >= fx.PAPER_R2OOS[model]).sum()
        numbers[f"fin{TOKENS[model]}SeedsReachPaper"] = _int(reached)
    nn_l2 = summary.loc[(REPLICATION_PANEL, "NN_l2")]
    numbers["finNnTwoBandWidth"] = _r2(nn_l2["high"] - nn_l2["low"])

    tests = b6_tests(results)
    outcomes = {name: ok for kind in tests.values() for name, ok in kind.items()}
    failed = sorted(name for name, ok in outcomes.items() if not ok)
    numbers.update(
        {
            "finTestsTotal": _int(len(outcomes)),
            "finTestsPassed": _int(len(outcomes) - len(failed)),
            "finBandModels": _int(len(tests["band"])),
            "finBandPassed": _int(sum(tests["band"].values())),
            "finSignModels": _int(len(tests["signs"])),
            "finSignsMatched": _int(sum(ok is True for ok in tests["signs"].values())),
            "finPairs": _int(len(tests["pairs"])),
            "finPairsHeld": _int(sum(ok is True for ok in tests["pairs"].values())),
        }
    )

    medians_g = summary.loc[REPLICATION_PANEL, "median"]
    medians_r = summary.loc["R", "median"]
    gaps = (medians_g - pd.Series(fx.PAPER_R2OOS)).abs().drop("NN_l2")
    rebuild = (medians_r - medians_g).abs()
    inside = [
        summary.loc[(REPLICATION_PANEL, m), "low"]
        <= fx.PAPER_R2OOS[m]
        <= summary.loc[(REPLICATION_PANEL, m), "high"]
        for m in MEDIAN_ABS_TOL
    ]
    l2, l1 = fx.LABELS["NN_l2"], fx.LABELS["NN_l1"]
    paths = fx.figure_b1_paths(results, forecasts)
    for model in ("Ridge", "RF"):
        numbers[f"fin{TOKENS[model]}PeakYear"] = _int(paths[model].idxmax())
        numbers[f"fin{TOKENS[model]}Peak"] = format_number(paths[model].max(), 1)
    claims = {
        "On Panel G the paper's value is inside our seed band for all six stochastic models": (
            all(inside)
        ),
        "On Panel G the only failed tests are NN(l2) > 0 and NN(l2) > NN(l1)": (
            failed == sorted([f"{l2} > 0", f"{l2} > {l1}"])
        ),
        "NN(l2)'s median is outside its tolerance: it passes the band test through the band": (
            abs(medians_g["NN_l2"] - fx.PAPER_R2OOS["NN_l2"]) > MEDIAN_ABS_TOL["NN_l2"]
        ),
        "Lasso's median is below the paper's value": (
            medians_g["Lasso"] < fx.PAPER_R2OOS["Lasso"]
        ),
        "Apart from NN(l2), Lasso's median is the farthest from the paper's": (
            gaps.idxmax() == "Lasso"
        ),
        "RF's median is positive on Panel G and negative on Panel R": (
            medians_g["RF"] > 0 > medians_r["RF"]
        ),
        "OLS loses more on Panel R than on Panel G": (
            medians_r["OLS"] < medians_g["OLS"]
        ),
        "From Panel G to Panel R, OLS and RF change the most": (
            set(rebuild.nlargest(2).index) == {"OLS", "RF"}
        ),
        "In Figure B1, Ridge and RF peak in the 1970s and end below half their peak": all(
            1970 <= paths[m].idxmax() < 1980 and paths[m].iloc[-1] < paths[m].max() / 2
            for m in ("Ridge", "RF")
        ),
        "In Figure B1, Lasso, GBRT and both networks end below the benchmark": all(
            paths[m].iloc[-1] < 0 for m in ("Lasso", "GBRT", "NN_l2", "NN_l1")
        ),
    }
    return numbers, claims


def robustness_numbers(results, robustness):
    """The robustness table: how much the other targets change the row."""
    table = fx.table_b1_robustness(results, robustness).set_index(["panel", "model"])
    main = table[fx.MAIN_TARGET]
    others = [t for t, _, _ in fx.ROBUSTNESS_COLUMNS if t != fx.MAIN_TARGET]
    crsp = [t for t in others if t != fx.RFCOMP_TARGET]
    simple = [
        t for t, premium, _ in fx.ROBUSTNESS_COLUMNS if premium == "Simple premium"
    ]
    panels = list(table.index.get_level_values("panel").unique())

    def agreement(target):
        """How many signs and rankings under ``target`` are those of the main target."""
        other = table[target]
        signs = int(((main > 0) == (other > 0)).sum())
        pairs = sum(
            (main[(p, a)] > main[(p, b)]) == (other[(p, a)] > other[(p, b)])
            for p in panels
            for a, b in fx.PAIRS
        )
        return signs, int(pairs)

    n_signs, n_pairs = len(main), len(panels) * len(fx.PAIRS)
    rfcomp_signs, rfcomp_pairs = agreement(fx.RFCOMP_TARGET)
    crsp_agreement = [agreement(t) for t in crsp]
    ridge = table.xs("Ridge", level="model")[others].to_numpy()
    lasso = table.xs("Lasso", level="model")[others].to_numpy()
    negative = [m for m, paper in fx.PAPER_R2OOS.items() if paper < 0]
    is_negative = table.index.get_level_values("model").isin(negative)
    ols_g = table.loc[(REPLICATION_PANEL, "OLS")]
    paper_ols = fx.PAPER_R2OOS["OLS"]
    rf_g_few = table.loc[(REPLICATION_PANEL, "RF"), fx.MAIN_TARGET]
    rf_g_all = results.loc[
        (results["panel"] == REPLICATION_PANEL) & (results["model"] == "RF"), "r2oos"
    ].median()

    numbers = {
        "finRobustRows": _int(len(others) * len(panels)),
        "finRfcompMaxShift": _r2((table[fx.RFCOMP_TARGET] - main).abs().max()),
        "finRfcompSameSigns": _int(rfcomp_signs),
        "finRfcompCells": _int(n_signs),
        "finRfcompSamePairs": _int(rfcomp_pairs),
        "finRfcompPairCells": _int(n_pairs),
        "finCrspSameSigns": _int(sum(s for s, _ in crsp_agreement)),
        "finCrspCells": _int(n_signs * len(crsp)),
        "finCrspSamePairs": _int(sum(p for _, p in crsp_agreement)),
        "finCrspPairCells": _int(n_pairs * len(crsp)),
        "finRidgeBeatsLassoRows": _int((ridge > lasso).sum()),
        "finRidgeRobustMin": _r2(ridge.min()),
        "finRidgeRobustMax": _r2(ridge.max()),
        "finRidgeNegativeRows": _int((ridge < 0).sum()),
        "finOlsSimpleG": _r2(ols_g[simple[0]]),
        "finOlsLogG": _r2(ols_g["eq_prem_log"]),
        "finRfGFewSeeds": _r2(rf_g_few),
    }
    claims = {
        "With the compounded risk-free rate every sign and ranking is unchanged": (
            rfcomp_signs == n_signs and rfcomp_pairs == n_pairs
        ),
        "The CRSP premia change at least one sign or ranking": (
            sum(s for s, _ in crsp_agreement) < n_signs * len(crsp)
            or sum(p for _, p in crsp_agreement) < n_pairs * len(crsp)
        ),
        "Ridge beats Lasso in every robustness row": bool((ridge > lasso).all()),
        "The models with negative values in the paper are negative in every robustness row": bool(
            (table.loc[is_negative, others] < 0).to_numpy().all()
        ),
        "Ridge's median is slightly negative (above -1) in at least one robustness row": (
            -1 < ridge.min() < 0
        ),
        "On Panel G OLS misses the anchor with both simple premia and meets it otherwise": all(
            (abs(ols_g[t] - paper_ols) > OLS_ANCHOR_TOL) == (t in simple)
            for t in [fx.MAIN_TARGET, *others]
        ),
        "RF's median on Panel G moves by more than a point from five seeds to all": (
            abs(rf_g_few - rf_g_all) > 1
        ),
    }
    return numbers, claims


def update_numbers(results, update_results, update_forecasts):
    """Table C2's last column and the verdict, next to Panels G and R over 1965-2021."""
    end_year = int(pd.DatetimeIndex(update_forecasts["date"]).year.max())
    medians = results.groupby(["panel", "model"])["r2oos"].median()
    update = update_results.groupby("model")["r2oos"].median()
    verdicts = {
        "G": dict(fx.verdict_checks(medians.loc["G"].to_dict())),
        "R": dict(fx.verdict_checks(medians.loc["R"].to_dict())),
        "Update": dict(fx.verdict_checks(update.to_dict())),
    }
    ols = update_forecasts[update_forecasts["model"] == "OLS"]
    ## Figure C2: how far the new years move each line from where it stood in 2021.
    paths = fx.figure_b1_paths(
        update_results.assign(panel=fx.UPDATE_PANEL), update_forecasts, fx.UPDATE_PANEL
    )
    last_old = fx.NEW_YEARS_START - 1
    move = max(abs(path.iloc[-1] - path.loc[last_old]) for path in paths.values())
    numbers = {f"fin{TOKENS[m]}Update": _r2(update[m]) for m in fx.PAPER_R2OOS}
    numbers["finUpdatePathMove"] = format_number(move, 1)
    for name, checks in verdicts.items():
        passed = sum(ok is True for ok in checks.values())
        numbers[f"finVerdictPassed{name}"] = _int(passed)
    numbers.update(
        {
            "finVerdictChecks": _int(len(verdicts["Update"])),
            "finUpdateEnd": _int(end_year),
            "finNewYears": _int(end_year - fx.NEW_YEARS_START + 1),
            "finUpdateForecasts": _int(ols["date"].nunique()),
        }
    )
    failed = {
        name: sorted(check for check, ok in checks.items() if ok is False)
        for name, checks in verdicts.items()
    }
    rf_, l2, l1 = fx.LABELS["RF"], fx.LABELS["NN_l2"], fx.LABELS["NN_l1"]
    claims = {
        "Through the latest year the failed checks are RF > 0, NN(l2) > 0, NN(l2) > NN(l1)": (
            failed["Update"] == sorted([f"{rf_} > 0", f"{l2} > 0", f"{l2} > {l1}"])
        ),
        "They are the checks that fail on Panel R over 1965-2021": (
            failed["Update"] == failed["R"]
        ),
    }
    return numbers, claims


def section_numbers(results, robustness, forecasts, update_results, update_forecasts):
    """Section 3's numbers and statements: (numbers, claims).

    ``numbers`` maps a command name to its formatted value; ``claims`` maps each
    statement the text makes in words to whether the results still support it.
    """
    numbers, claims = {}, {}
    for part_numbers, part_claims in (
        design_numbers(results, robustness, forecasts),
        replication_numbers(results, forecasts),
        robustness_numbers(results, robustness),
        update_numbers(results, update_results, update_forecasts),
    ):
        repeated = numbers.keys() & part_numbers.keys()
        if repeated:
            raise ValueError(f"Number names written twice: {sorted(repeated)}")
        numbers.update(part_numbers)
        claims.update({claim: bool(holds) for claim, holds in part_claims.items()})
    numbers["finStaleClaims"] = _int(sum(not holds for holds in claims.values()))
    return numbers, claims


def main(output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    numbers, claims = section_numbers(
        pd.read_csv(output_dir / fx.RESULTS_FILE),
        pd.read_csv(output_dir / fx.ROBUSTNESS_FILE),
        pd.read_parquet(output_dir / fx.FORECASTS_FILE),
        pd.read_csv(output_dir / fx.UPDATE_RESULTS_FILE),
        pd.read_parquet(output_dir / fx.UPDATE_FORECASTS_FILE),
    )
    write_numbers(output_dir / NUMBERS_FILE, numbers)
    stale = [claim for claim, holds in claims.items() if not holds]
    print(
        f"Wrote {len(numbers)} numbers for Section 3. "
        f"{len(stale)} of its {len(claims)} statements no longer hold."
    )
    for claim in stale:
        print(f"  No longer true: {claim}")


if __name__ == "__main__":
    main()
