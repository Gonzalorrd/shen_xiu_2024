"""Unit tests for the tree models in models.py (random forest and GBRT).

The tests check what the paper specifies (Table B2 ranges, subbagging without
replacement), that tuning is correct and reproducible, and that each model can
learn a strong signal through the expanding-window engine. Small grids keep the
suite fast in CI; the production grids are checked separately.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingRegressor

import expanding_window as ew
import models

SMALL_RF_GRID = {
    "max_depth": (1, 3),
    "max_features": (1, 2),
    "sample_share": (0.3, 1.0),
}
SMALL_GBRT_GRID = {"max_depth": (1, 2), "learning_rate": (0.1, 0.5), "max_trees": 5}
## A model that learns a strong signal must clearly beat the prevailing mean.
STRONG_SIGNAL_MIN_R2OOS = 50.0  # percent


def _regression_data(n=40, p=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    y = 2 * X[:, 0] + rng.standard_normal(n) * 0.1
    return X, y


def _strong_signal_panel(seed=0):
    """Annual panel 1947-2021 where y_t = 2 x1_{t-1} + small noise."""
    years = pd.date_range("1947-12-31", "2021-12-31", freq="YE", name="date")
    rng = np.random.default_rng(seed)
    panel = pd.DataFrame(
        {"x1": rng.standard_normal(len(years)), "x2": rng.standard_normal(len(years))},
        index=years,
    )
    panel["y"] = 2 * panel["x1"].shift(1) + 0.1 * rng.standard_normal(len(years))
    return panel


###############################################################################
## The production grids match the paper's Table B2 (Finance 1)
###############################################################################


def test_rf_grid_spans_table_b2_ranges():
    """Depth 1-20, features per split 1-15, sample share 0.05-1, 500 trees."""
    grid = models.RF_GRID
    assert (min(grid["max_depth"]), max(grid["max_depth"])) == (1, 20)
    assert (min(grid["max_features"]), max(grid["max_features"])) == (1, 15)
    assert (min(grid["sample_share"]), max(grid["sample_share"])) == (0.05, 1.0)
    assert models.RF_N_TREES == 500


def test_gbrt_grid_is_table_b2_in_full():
    """Depth 1-5, trees 1-10, and the seven learning rates of Table B2."""
    grid = models.GBRT_GRID
    assert grid["max_depth"] == (1, 2, 3, 4, 5)
    assert grid["learning_rate"] == (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
    assert grid["max_trees"] == 10


###############################################################################
## Random forest by subbagging
###############################################################################


def test_forest_subsamples_without_replacement():
    """Subbagging: no bootstrap, at least one row per tree, features capped at p."""
    forest = models.make_subbagged_forest(
        max_depth=3, max_features=15, sample_share=0.05,
        n_obs=17, n_predictors=4, n_trees=10, random_state=0,
    )  # fmt: skip
    assert forest.bootstrap is False
    assert forest.max_samples == 1  # round(0.05 * 17) = 1
    assert forest.estimator.max_features == 4


def test_forest_picks_a_grid_candidate_and_is_reproducible():
    """The chosen parameters come from the grid, and the same seed gives the same forecast."""
    X, y = _regression_data()
    first = models.SubbaggedForest(
        3, grid=SMALL_RF_GRID, n_trees=20, cv_trees=10, n_jobs=1
    )
    again = models.SubbaggedForest(
        3, grid=SMALL_RF_GRID, n_trees=20, cv_trees=10, n_jobs=1
    )
    first.fit(X, y)
    again.fit(X, y)
    assert first.best_params_ in first.candidates()
    np.testing.assert_array_equal(first.predict(X), again.predict(X))


###############################################################################
## GBRT
###############################################################################


def test_gbrt_staged_cv_equals_refitting_each_number_of_trees():
    """Scoring 1..T trees with staged_predict gives the same CV error as T separate fits."""
    X, y = _regression_data()
    splits = models.cv_splits(len(y), random_state=0, n_folds=5)
    staged = models.gbrt_cv_errors(X, y, splits, (2,), (0.1,), 4, random_state=0)
    for n_trees in range(1, 5):
        brute = 0.0
        for train, valid in splits:
            fit = GradientBoostingRegressor(
                n_estimators=n_trees, max_depth=2, learning_rate=0.1, random_state=0
            ).fit(X[train], y[train])
            brute += np.sum((y[valid] - fit.predict(X[valid])) ** 2)
        assert staged[0, 0, n_trees - 1] == pytest.approx(brute)


def test_gbrt_picks_a_grid_candidate_and_is_reproducible():
    """The chosen (depth, rate, trees) lie in the grid; the same seed gives the same forecast."""
    X, y = _regression_data()
    first = models.TunedGBRT(5, grid=SMALL_GBRT_GRID).fit(X, y)
    again = models.TunedGBRT(5, grid=SMALL_GBRT_GRID).fit(X, y)
    params = first.best_params_
    assert params["max_depth"] in SMALL_GBRT_GRID["max_depth"]
    assert params["learning_rate"] in SMALL_GBRT_GRID["learning_rate"]
    assert 1 <= params["n_estimators"] <= SMALL_GBRT_GRID["max_trees"]
    np.testing.assert_array_equal(first.predict(X), again.predict(X))


###############################################################################
## Both models learn a strong signal through the engine
###############################################################################


@pytest.mark.parametrize(
    "model",
    [
        models.SubbaggedForest(
            0, grid=SMALL_RF_GRID, n_trees=50, cv_trees=10, n_jobs=1
        ),
        models.TunedGBRT(0, grid=SMALL_GBRT_GRID),
    ],
    ids=["RF", "GBRT"],
)
def test_tree_models_learn_a_strong_signal_out_of_sample(model):
    """With y_t = 2 x1_{t-1} + noise, each model beats the prevailing mean by a wide margin."""
    out = ew.run(
        _strong_signal_panel(), model, "1990", target="y",
        predictors=["x1", "x2"], first_train="1948", end="2021",
    )  # fmt: skip
    assert ew.r2oos(out) > STRONG_SIGNAL_MIN_R2OOS
