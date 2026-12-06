"""Tests for the numbers of Section 3 of the report, on synthetic results."""

import numpy as np
import pandas as pd
import pytest

import finance1_exhibits as fx
import finance1_numbers as fn

## Shifts from the paper's values that mimic what we found: NN(l2) far below the
## paper and below NN(l1) on both panels, but with one lucky seed on Panel G, so
## the paper's value is inside its seed band; RF below zero on Panel R.
OUR_FINDINGS = {("G", "NN_l2"): -13.0, ("R", "NN_l2"): -13.0, ("R", "RF"): -6.0}
LUCKY_SEED = {("G", "NN_l2", 0): 8.0}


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
    runs = results[["panel", "model", "seed"]].drop_duplicates()
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "panel": run.panel, "model": run.model, "seed": run.seed,
                    "date": dates, "y": y, "benchmark": 0.0,
                    "y_hat": 0.5 * y + rng.standard_normal(len(dates)),
                }
            )
            for run in runs.itertuples()
        ],
        ignore_index=True,
    )  # fmt: skip


def _inputs(shifts, overrides=None):
    """Everything section_numbers reads, in the runners' formats."""
    results = _results(shifts, overrides)
    first = results[results["seed"] < 3]
    targets = [t for t, _, _ in fx.ROBUSTNESS_COLUMNS if t != fx.MAIN_TARGET]
    robustness = pd.concat([first.assign(target=t) for t in targets], ignore_index=True)
    update_results = results[results["panel"] == "R"].drop(columns="panel")
    update_forecasts = _forecasts(results[results["panel"] == "R"], last_year=2025)
    return results, robustness, _forecasts(results), update_results, update_forecasts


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


def test_main_writes_the_numbers_file(tmp_path):
    results, robustness, forecasts, update_results, update_forecasts = _inputs(
        OUR_FINDINGS
    )
    results.to_csv(tmp_path / fx.RESULTS_FILE, index=False)
    robustness.to_csv(tmp_path / fx.ROBUSTNESS_FILE, index=False)
    forecasts.to_parquet(tmp_path / fx.FORECASTS_FILE)
    update_results.to_csv(tmp_path / fx.UPDATE_RESULTS_FILE, index=False)
    update_forecasts.to_parquet(tmp_path / fx.UPDATE_FORECASTS_FILE)
    fn.main(tmp_path)
    text = (tmp_path / fn.NUMBERS_FILE).read_text()
    assert r"\newcommand{\finNSeeds}{5}" in text
    assert r"\newcommand{\finStaleClaims}{" in text
