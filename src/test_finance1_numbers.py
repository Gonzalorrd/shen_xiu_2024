"""Tests for the numbers of Section 3 of the report, on synthetic results."""

import numpy as np
import pandas as pd
import pytest

import finance1_exhibits as fx
import finance1_files as files
import finance1_numbers as fn
import run_finance1_rules as rr

## Shifts from the paper's values that mimic what we found: NN(l2) far below the
## paper and below NN(l1) on both panels, but with one lucky seed on Panel G, so
## the paper's value is inside its seed band; RF below zero on Panel R.
OUR_FINDINGS = {("G", "NN_l2"): -13.0, ("R", "NN_l2"): -13.0, ("R", "RF"): -6.0}
LUCKY_SEED = {("G", "NN_l2", 0): 8.0}
## Rule 3 needs the forest's first ten seeds; with ten seeds, two lucky NN(l2) runs
## keep the paper's value inside its seed band.
TEN_SEEDS = {
    "n_seeds": 10,
    "overrides": {("G", "NN_l2", 0): 8.0, ("G", "NN_l2", 1): 8.0},
}
## log(lambda) of the networks' fake forecasts, in turn: one in four windows (15 of
## 57) at Table B2's lowest point.
MAIN_CHOICES = [-2.0, -1.5, -1.0, -0.5]


def _results(shifts, overrides=None, n_seeds=5, seed=0):
    """R2oos per panel, model and seed around the paper's values (OLS: one seed).

    ``shifts`` moves a (panel, model) from the paper's value; ``overrides`` sets
    the R2oos of single (panel, model, seed) runs.
    """
    overrides = LUCKY_SEED if overrides is None else overrides
    rng = np.random.default_rng(seed)
    rows = []
    for panel in fn.PANELS:
        for model, paper in fx.PAPER_R2OOS.items():
            for s in [0] if model == "OLS" else range(n_seeds):
                noise = 0.0 if model == "OLS" else rng.normal(0, 0.2)
                value = paper + shifts.get((panel, model), 0.0) + noise
                value = overrides.get((panel, model, s), value)
                rows.append({"panel": panel, "model": model, "seed": s, "r2oos": value})
    return pd.DataFrame(rows)


def _forecasts(results, last_year=2021, seed=0):
    """Fake forecasts behind every run in ``results`` (the figure paths need them)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1965-12-31", f"{last_year}-12-31", freq="YE")
    y = rng.standard_normal(len(dates))
    lambdas = np.exp(np.resize(MAIN_CHOICES, len(dates)))
    runs = results[["panel", "model", "seed"]].drop_duplicates()
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "panel": run.panel, "model": run.model, "seed": run.seed,
                    "date": dates, "y": y, "benchmark": 0.0,
                    "y_hat": 0.5 * y + rng.standard_normal(len(dates)),
                    "lambda_": lambdas if run.model.startswith("NN") else np.nan,
                }
            )
            for run in runs.itertuples()
        ],
        ignore_index=True,
    )  # fmt: skip


def _rules(results, gap=-1.0, l2_below=1):
    """Outputs of the rule 3 and 4 diagnostics that agree with ``results``.

    The forest's 50-tree runs are the main runs on the first ten seeds, and its
    500-tree median differs by ``gap``. Of every 20 wide-grid choices, ``l2_below``
    of NN(l2)'s and 7 of NN(l1)'s fall below -2, and NN(l1)'s median is -2. On the
    centred grid NN(l1) loses 4 points, so it stays within its tolerance.
    """
    forest = results[(results["panel"] == "G") & (results["model"] == "RF")]
    first = forest[forest["seed"] < rr.RF_SEEDS]
    rf_cv_trees = pd.concat(
        [
            first.assign(cv_trees=50),
            first.assign(cv_trees=500, r2oos=first["r2oos"] + gap),
        ],
        ignore_index=True,
    )[["panel", "model", "cv_trees", "seed", "r2oos"]]
    patterns = {
        "NN_l2": [-2.5] * l2_below + [-1.5] * (12 - l2_below) + [-1.0] * 8,
        "NN_l1": [-3.0] * 3 + [-2.5] * 4 + [-2.0] * 6 + [-1.5] * 4 + [0.5] * 3,
    }
    windows = range(17, 74)
    runs = [(s, n) for s in range(rr.WIDE_SEEDS) for n in windows]
    nn_wide_grid = pd.concat(
        [
            pd.DataFrame(runs, columns=["seed", "n_train"]).assign(
                panel=panel, model=model, log_lambda=np.resize(pattern, len(runs))
            )
            for panel in fn.PANELS
            for model, pattern in patterns.items()
        ],
        ignore_index=True,
    )[["panel", "model", "seed", "n_train", "log_lambda"]]
    l1 = results[results["model"] == "NN_l1"]
    nn_centred = l1.assign(
        r2oos=l1["r2oos"] - 4.0,
        grid_low=-3.5,
        grid_high=-0.5,
        grid_points=7,
        at_low_edge=0.05,
        at_high_edge=0.10,
    )
    return {
        "rf_cv_trees": rf_cv_trees,
        "nn_wide_grid": nn_wide_grid,
        "nn_centred": nn_centred.reset_index(drop=True),
    }


def _inputs(shifts, overrides=None, n_seeds=5):
    """Everything section_numbers reads, in the committed files' formats."""
    results = _results(shifts, overrides, n_seeds)
    first = results[results["seed"] < 3]
    targets = [t for t, _, _ in fx.ROBUSTNESS_COLUMNS if t != fx.MAIN_TARGET]
    robustness = pd.concat([first.assign(target=t) for t in targets], ignore_index=True)
    update_results = results[results["panel"] == "R"].assign(end_year=2025)
    update_forecasts = _forecasts(results[results["panel"] == "R"], last_year=2025)
    update_gains = fx.update_cumulative_gain(update_results, update_forecasts)
    return results, robustness, _forecasts(results), update_results, update_gains


def test_tolerances_match_the_pre_registered_tests():
    tf = pytest.importorskip("test_finance1")
    assert fn.OLS_ANCHOR_TOL == tf.OLS_ANCHOR_TOL
    assert fn.MEDIAN_ABS_TOL == tf.MEDIAN_ABS_TOL
    assert fn.REPLICATION_PANEL == tf.REPLICATION_PANEL
    assert fx.BAND_QUANTILES == tf.SEED_BAND_QUANTILES


def test_b6_tests_follow_the_rules_of_test_finance1():
    """A model passes the band test through the band or through the tolerance."""
    shifts = {
        ("G", "NN_l2"): -10.0,  # median far off, but a lucky seed puts 1.41 in the band
        ("G", "Lasso"): -4.0,  # median within Lasso's tolerance of 5
        ("G", "RF"): -3.0,  # neither: narrow band, beyond RF's tolerance of 1.5
    }
    tests = fn.b6_tests(_results(shifts))
    assert tests["band"]["NN(ℓ2) seed band"] is True
    assert tests["band"]["Lasso seed band"] is True
    assert tests["band"]["RF seed band"] is False
    assert tests["anchor"] == {"OLS anchor": True}
    assert tests["signs"]["NN(ℓ2) > 0"] is False and tests["signs"]["RF > 0"] is False
    assert tests["pairs"]["NN(ℓ2) > NN(ℓ1)"] is True  # -8.6 > -10.31
    assert len(tests["signs"]) == 7 and len(tests["pairs"]) == 3


def test_numbers_are_formatted_for_latex():
    numbers, _ = fn.section_numbers(*_inputs(OUR_FINDINGS))
    assert all(name.startswith("fin") and name.isalpha() for name in numbers)
    assert all(isinstance(value, str) for value in numbers.values())
    assert numbers["finPaperLasso"] == r"\ensuremath{-}12.19"
    assert numbers["finNSeeds"] == "5" and numbers["finRobustSeeds"] == "3"
    assert numbers["finNForecasts"] == "57" and numbers["finFirstWindow"] == "17"
    assert numbers["finUpdateEnd"] == "2025" and numbers["finNewYears"] == "4"
    assert numbers["finTestsTotal"] == "17" and numbers["finVerdictChecks"] == "10"


def test_statements_hold_for_results_like_ours_and_fail_otherwise():
    _, ours = fn.section_numbers(*_inputs(OUR_FINDINGS))
    numbers, paper_like = fn.section_numbers(*_inputs({}, overrides={}))
    for claim in [
        "On Panel G the only failed tests are NN(l2) > 0 and NN(l2) > NN(l1)",
        "RF's median is positive on Panel G and negative on Panel R",
        "Through the latest year the failed checks are RF > 0, NN(l2) > 0, NN(l2) > NN(l1)",
    ]:
        assert ours[claim] is True
        assert paper_like[claim] is False
    assert ours["They are the checks that fail on Panel R over 1965-2021"] is True
    stale = sum(not holds for holds in paper_like.values())
    assert numbers["finStaleClaims"] == str(stale) and stale > 0


def test_robustness_counts_compare_each_target_with_the_main_one():
    results, robustness, *_ = _inputs(OUR_FINDINGS)
    ridge = robustness["model"] == "Ridge"
    flip = ridge & (robustness["target"] == "eq_prem") & (robustness["panel"] == "G")
    robustness.loc[flip, "r2oos"] = -0.5  # Ridge turns negative under one premium
    numbers, claims = fn.robustness_numbers(results, robustness)
    assert numbers["finRfcompSameSigns"] == numbers["finRfcompCells"] == "14"
    assert numbers["finCrspCells"] == "56" and numbers["finCrspSameSigns"] == "55"
    assert numbers["finRidgeNegativeRows"] == "1"
    assert numbers["finRidgeRobustMin"] == r"\ensuremath{-}0.50"
    slightly_negative = (
        "Ridge's median is slightly negative (above -1) in at least one robustness row"
    )
    assert claims[slightly_negative]
    assert claims["Ridge beats Lasso in every robustness row"]


def test_the_text_names_the_median_the_risk_free_convention_moves_most():
    results, robustness, *_ = _inputs(OUR_FINDINGS)
    claim = (
        "With the compounded risk-free rate, GBRT's median on Panel G moves the most"
    )
    rfcomp = robustness["target"] == fx.RFCOMP_TARGET
    gbrt_g = rfcomp & (robustness["model"] == "GBRT") & (robustness["panel"] == "G")
    robustness.loc[gbrt_g, "r2oos"] += 4.71
    numbers, claims = fn.robustness_numbers(results, robustness)
    assert numbers["finRfcompMaxShift"] == "4.71" and claims[claim]
    nn_r = rfcomp & (robustness["model"] == "NN_l1") & (robustness["panel"] == "R")
    robustness.loc[nn_r, "r2oos"] -= 6.0  # now NN(l1) on Panel R moves the most
    _, claims = fn.robustness_numbers(results, robustness)
    assert not claims[claim]


def test_the_log_premium_anchor_is_given_with_each_risk_free_rate():
    results, robustness, *_ = _inputs(OUR_FINDINGS)
    ols_g = (robustness["model"] == "OLS") & (robustness["panel"] == "G")
    for target, value in [("eq_prem_log", -82.70), ("eq_prem_log_rfcomp", -82.67)]:
        robustness.loc[ols_g & (robustness["target"] == target), "r2oos"] = value
    numbers, _ = fn.robustness_numbers(results, robustness)
    assert numbers["finOlsLogG"] == r"\ensuremath{-}82.70"
    assert numbers["finOlsLogRfcompG"] == r"\ensuremath{-}82.67"


def test_rule_statements_hold_for_outcomes_like_ours():
    results, _, forecasts, *_ = _inputs(OUR_FINDINGS, **TEN_SEEDS)
    numbers, claims = fn.rules_numbers(results, forecasts, _rules(results))
    assert [claim for claim, holds in claims.items() if not holds] == []
    assert numbers["finRuleRfGap"] == "1.00"
    assert numbers["finRuleNnTwoBelowG"] == r"5\%"
    assert numbers["finRuleNnOneBelowR"] == r"35\%"
    assert numbers["finNnTwoAtLowG"] == r"26\%"  # 15 of the 57 windows
    assert numbers["finRuleNnOneMedianChoice"] == r"\ensuremath{-}2.0"
    assert numbers["finRuleCentredLow"] == r"\ensuremath{-}3.5"
    assert numbers["finRuleCentredEdgeMax"] == r"10\%"
    assert numbers["finRuleCentredTestsPassed"] == "16"


def test_rule_statements_fail_when_the_outcomes_differ():
    results, _, forecasts, *_ = _inputs(OUR_FINDINGS, **TEN_SEEDS)
    rules = _rules(results, gap=-2.0, l2_below=3)
    rules["rf_cv_trees"].loc[0, "r2oos"] += 0.1  # no longer the main run's forest
    l1 = rules["nn_centred"].assign(r2oos=rules["nn_centred"]["r2oos"] + 10.0)
    rules["nn_centred"] = pd.concat([l1, l1.assign(model="NN_l2")])  # both get a run
    _, claims = fn.rules_numbers(results, forecasts, rules)
    stale = {claim for claim, holds in claims.items() if not holds}
    assert stale == {
        "With 50 CV trees the diagnostic reproduces Table B1's forest on those seeds",
        "The forest's medians with 50 and 500 CV trees differ by no more than its tolerance",
        "Fewer than 10% of NN(l2)'s choices fall below Table B2's range, on both panels",
        fn.ONLY_L1_CENTRED,
        "On its robustness grid NN(l1)'s median is lower than on Table B2's, on both panels",
        "NN(l2) ranks above NN(l1) on its robustness grid, on both panels",
        "With NN(l1) on its robustness grid, only NN(l2) > 0 fails on Panel G",
    }


def test_a_rule_4_run_without_nn_l1_counts_as_a_stale_statement():
    results, _, forecasts, *_ = _inputs(OUR_FINDINGS, **TEN_SEEDS)
    rules = _rules(results)
    rules["nn_centred"] = rules["nn_centred"].iloc[0:0]  # rule 4 selected no network
    numbers, claims = fn.rules_numbers(results, forecasts, rules)
    assert claims[fn.ONLY_L1_CENTRED] is False
    assert "finRuleNnOneCentredG" not in numbers


def test_missing_rule_outputs_count_as_a_stale_statement():
    numbers, claims = fn.section_numbers(*_inputs(OUR_FINDINGS))
    assert claims[fn.RULES_MISSING] is False
    assert not any(name.startswith("finRule") for name in numbers)


@pytest.fixture
def committed(tmp_path, monkeypatch):
    """Point finance1_files at temporary folders; returns the output one."""
    manual, output = tmp_path / "manual", tmp_path / "output"
    manual.mkdir()
    output.mkdir()
    monkeypatch.setattr(files, "MANUAL_DATA_DIR", manual)
    monkeypatch.setattr(files, "OUTPUT_DIR", output)
    return output


def _commit(inputs, rules=None):
    """Save synthetic inputs where the runners commit the real ones."""
    results, robustness, forecasts, update_results, update_gains = inputs
    for panel in fn.PANELS:
        results[results["panel"] == panel].to_csv(files.results(panel), index=False)
        on_panel = robustness[robustness["panel"] == panel]
        on_panel.to_csv(files.robustness(panel), index=False)
    forecasts[forecasts["panel"] == "G"].to_parquet(files.forecasts("G"))
    update_results.to_csv(files.update_results(), index=False)
    update_gains.to_csv(files.update_cumulative_gain(), index=False)
    for key, frame in (rules or {}).items():
        frame.to_csv(fn.RULE_FILES[key](), index=False)


def test_main_writes_the_numbers_file_from_the_committed_results(committed):
    """No Panel R forecasts: Panel G's, the R2oos and Figure C2's lines are enough."""
    _commit(_inputs(OUR_FINDINGS))
    assert not files.forecasts("R").exists()  # never committed
    fn.main(committed)
    text = (committed / fn.NUMBERS_FILE).read_text(encoding="utf-8")
    assert r"\csname stat@finNSeeds\endcsname{5}" in text
    assert r"\csname stat@finStaleClaims\endcsname{" in text
    assert r"\csname stat@finUpdatePathMove\endcsname{" in text
    assert "finRule" not in text


def test_main_reads_the_rule_outputs_when_all_exist(committed):
    inputs = _inputs(OUR_FINDINGS, **TEN_SEEDS)
    rules = _rules(inputs[0])
    _commit(inputs, {k: v for k, v in rules.items() if k != "nn_wide_grid"})
    assert fn.read_rules() is None  # one file missing: none is used
    _commit(inputs, rules)
    fn.main(committed)
    text = (committed / fn.NUMBERS_FILE).read_text(encoding="utf-8")
    assert r"\csname stat@finRuleRfGap\endcsname{1.00}" in text
