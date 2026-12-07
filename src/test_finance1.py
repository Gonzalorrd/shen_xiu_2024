"""Pre-registered tests for the Finance 1 replication (Table 2 of Shen & Xiu, 2024).

These tolerances are frozen before the first full run, as Appendix B.6 requires.
They live in their own pull request, ahead of the code that produces results,
so the commit history shows they were not tuned to the results. Do not loosen a
tolerance after seeing results: a miss is a finding to report in Table B1.

What the paper reports (Table 2, row "Finance 1"; R2oos in percent over the 57
annual forecasts 1965-2021, expanding window from 1948):

    Ridge 0.80 | Lasso -12.19 | OLS -81.08 | RF 1.30 | GBRT -14.21 |
    NN(l2) 1.41 | NN(l1) -10.31

The checks follow Appendix B.6:

1. OLS anchor. OLS has no tuning and no randomness, so it tests only the data,
   the timing, the window and the R2oos formula: |R2oos - (-81.08)| <= 2 on
   Panel G.
2. Seed band for the stochastic models. Each is run under 50 seeds; the
   reported number is the median. It passes if the paper's value lies inside
   our 5-95% seed band, or within an absolute tolerance of the median.
3. The claim itself. Signs match, and each shrinkage method beats its sparse
   counterpart: Ridge > Lasso, RF > GBRT, NN(l2) > NN(l1).

Results are read from ``finance1_r2oos.csv`` in OUTPUT_DIR, written by
``run_finance1.py`` (one row per panel, model and seed, with R2oos in percent).
Until that file exists these tests skip, so CI stays green before the code lands.

One check is about the code, not the paper: the file must hold every model on
both panels, under all 50 seeds (OLS once). It carries no marker, so a short or
partial run fails the normal test run instead of being reported as a finding,
and a model missing from the file fails the tests that read it.

The tests that compare our results with the paper carry the ``replication``
marker, as the Monte Carlo tolerances do. A failure there is a finding about how
well we replicate the paper, not a bug in the code. The normal test run
(``pytest -m "not replication"``) therefore leaves them out, and the pipeline
reports them separately. The marker changes where the tests run, never what
they require.

The design unit tests of B.6(4) (74 rows, a 17-observation first window, R2oos = 0
when the forecast equals the benchmark) come with ``expanding_window.py``.
"""

from pathlib import Path

import pandas as pd
import pytest

from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
RESULTS_FILE = "finance1_r2oos.csv"

###############################################################################
## Paper targets (Table 2, Finance 1 row), R2oos in percent
###############################################################################

PAPER_R2OOS = {
    "Ridge": 0.80,
    "Lasso": -12.19,
    "OLS": -81.08,
    "RF": 1.30,
    "GBRT": -14.21,
    "NN_l2": 1.41,
    "NN_l1": -10.31,
}

###############################################################################
## Pre-registered tolerances (frozen; Appendix B.6)
###############################################################################

## 1. OLS anchor: slack only for revisions between Goyal's data vintages.
OLS_ANCHOR_TOL = 2.0  # percentage points

## 2. Seed band: number of seeds, band quantiles, and absolute tolerance around
##    the median for each stochastic model. Lasso, GBRT and NN(l1) get a wider
##    tolerance because their errors are dominated by a few bad years.
N_SEEDS = 50
SEED_BAND_QUANTILES = (0.05, 0.95)
MEDIAN_ABS_TOL = {
    "Ridge": 1.0,
    "RF": 1.5,
    "NN_l2": 1.5,
    "Lasso": 5.0,
    "GBRT": 5.0,
    "NN_l1": 5.0,
}

## 3. The claim: expected signs and shrinkage-beats-selection pairs.
POSITIVE_MODELS = ["Ridge", "RF", "NN_l2"]
NEGATIVE_MODELS = ["Lasso", "GBRT", "NN_l1", "OLS"]
SHRINKAGE_BEATS_SELECTION = [("Ridge", "Lasso"), ("RF", "GBRT"), ("NN_l2", "NN_l1")]

## The replication tests run on Panel G (Goyal's posted data), the authors' input.
REPLICATION_PANEL = "G"

###############################################################################
## Helpers
###############################################################################


def _load_results_or_skip(panel=REPLICATION_PANEL):
    """Load run_finance1.py's results for one panel, or skip if not built yet."""
    path = OUTPUT_DIR / RESULTS_FILE
    if not path.exists():
        pytest.skip(f"{RESULTS_FILE} not found in OUTPUT_DIR; run `doit` first.")
    results = pd.read_csv(path)
    return results[results["panel"] == panel]


def _seed_r2oos(results, model):
    """R2oos across seeds for one model (one value for deterministic OLS)."""
    values = results.loc[results["model"] == model, "r2oos"]
    if values.empty:
        pytest.fail(f"No results for {model} in {RESULTS_FILE}.")
    return values


def _median_r2oos(results, model):
    """The reported number for a model: the median across seeds."""
    return _seed_r2oos(results, model).median()


###############################################################################
## The results file is complete (a code check, so no replication marker)
###############################################################################


@pytest.mark.parametrize("panel", ["G", "R"])
@pytest.mark.parametrize("model", list(PAPER_R2OOS))
def test_results_hold_every_model_under_every_seed(model, panel):
    """A short or partial run fails here instead of being reported as a finding."""
    results = _load_results_or_skip(panel)
    seeds = results.loc[results["model"] == model, "seed"]
    expected = N_SEEDS if model in MEDIAN_ABS_TOL else 1  # OLS runs once
    assert len(seeds) == seeds.nunique() == expected, (
        f"Panel {panel}, {model}: {len(seeds)} runs ({seeds.nunique()} distinct "
        f"seeds), expected {expected}"
    )


###############################################################################
## 1. OLS anchor
###############################################################################


@pytest.mark.replication
def test_ols_matches_paper_anchor():
    """OLS R2oos on Panel G is within 2 points of the paper's -81.08."""
    results = _load_results_or_skip()
    r2 = _median_r2oos(results, "OLS")
    assert abs(r2 - PAPER_R2OOS["OLS"]) <= OLS_ANCHOR_TOL, (
        f"OLS R2oos {r2:.2f}, paper {PAPER_R2OOS['OLS']} +/- {OLS_ANCHOR_TOL}"
    )


###############################################################################
## 2. Seed band for the stochastic models
###############################################################################


@pytest.mark.replication
@pytest.mark.parametrize("model", list(MEDIAN_ABS_TOL))
def test_paper_value_inside_seed_band_or_median_tolerance(model):
    """The paper's value lies in our 5-95% seed band, or near our median."""
    results = _load_results_or_skip()
    values = _seed_r2oos(results, model)
    low, high = values.quantile(list(SEED_BAND_QUANTILES))
    median = values.median()
    paper = PAPER_R2OOS[model]
    inside_band = low <= paper <= high
    near_median = abs(median - paper) <= MEDIAN_ABS_TOL[model]
    assert inside_band or near_median, (
        f"{model}: paper {paper}, our median {median:.2f} "
        f"(tol {MEDIAN_ABS_TOL[model]}), band [{low:.2f}, {high:.2f}]"
    )


###############################################################################
## 3. The claim: signs and shrinkage beats selection
###############################################################################


@pytest.mark.replication
@pytest.mark.parametrize("model", POSITIVE_MODELS)
def test_shrinkage_models_beat_the_benchmark(model):
    """Ridge, RF and NN(l2) have a positive median R2oos, as in the paper."""
    results = _load_results_or_skip()
    assert _median_r2oos(results, model) > 0


@pytest.mark.replication
@pytest.mark.parametrize("model", NEGATIVE_MODELS)
def test_sparse_models_and_ols_lose_to_the_benchmark(model):
    """Lasso, GBRT, NN(l1) and OLS have a negative median R2oos, as in the paper."""
    results = _load_results_or_skip()
    assert _median_r2oos(results, model) < 0


@pytest.mark.replication
@pytest.mark.parametrize("shrinkage,selection", SHRINKAGE_BEATS_SELECTION)
def test_shrinkage_beats_its_sparse_counterpart(shrinkage, selection):
    """Ridge > Lasso, RF > GBRT and NN(l2) > NN(l1): the paper's central claim."""
    results = _load_results_or_skip()
    assert _median_r2oos(results, shrinkage) > _median_r2oos(results, selection)


###############################################################################
## Consistency of the frozen constants themselves
###############################################################################


def test_pre_registered_constants_are_consistent():
    """Every model has a paper target; the signs agree with the paper's numbers."""
    assert set(MEDIAN_ABS_TOL) | {"OLS"} == set(PAPER_R2OOS)
    assert all(PAPER_R2OOS[m] > 0 for m in POSITIVE_MODELS)
    assert all(PAPER_R2OOS[m] < 0 for m in NEGATIVE_MODELS)
    assert all(PAPER_R2OOS[s] > PAPER_R2OOS[l] for s, l in SHRINKAGE_BEATS_SELECTION)
