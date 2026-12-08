"""Unit tests for the nonlinear models in models.py (RF, GBRT, NN(l2), NN(l1)).

The tests check what the paper specifies (Table B2 grids, subbagging without
replacement, plain SGD on a penalized loss), that tuning is correct and reproducible, and that each model can
learn a strong signal through the expanding-window engine. Small grids keep the
suite fast in CI; the production grids are checked separately. The last test
covers the Ridge and Lasso adapter, whose estimator is tested in test_penalized.py.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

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
    """Subbagging: each tree sees share x n DISTINCT rows; features capped at p."""
    X = np.arange(40.0).reshape(20, 2)  # row i is identifiable by its first column
    y = np.arange(20.0)
    trees = models.fit_subbagged_trees(
        X, y, max_depth=None, max_features=15, sample_share=0.5, n_trees=30,
        rng=np.random.default_rng(0),
    )  # fmt: skip
    for tree in trees:
        assert tree.max_features == 2
        # Grown to purity on distinct rows, the tree has one leaf per row it saw.
        assert tree.tree_.n_node_samples[0] == 10
        assert tree.get_n_leaves() == 10
    assert models.subsample_size(0.05, 17) == 1  # at least one row


def test_fast_tree_fit_equals_standard_sklearn_fit():
    """Skipping scikit-learn's input checks leaves every tree exactly as a standard fit."""
    X, y = _regression_data(n=30, p=5)
    trees = models.fit_subbagged_trees(
        X, y, max_depth=4, max_features=3, sample_share=0.6, n_trees=5,
        rng=np.random.default_rng(1),
    )  # fmt: skip
    rng = np.random.default_rng(1)
    for tree, tree_seed in zip(trees, rng.integers(np.iinfo(np.int32).max, size=5)):
        rows = rng.permutation(30)[:18]
        standard = DecisionTreeRegressor(
            max_depth=4, max_features=3, random_state=int(tree_seed)
        ).fit(X[rows], y[rows])
        np.testing.assert_array_equal(tree.predict(X), standard.predict(X))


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
    two_workers = models.SubbaggedForest(
        3, grid=SMALL_RF_GRID, n_trees=20, cv_trees=10, n_jobs=2
    ).fit(X, y)
    np.testing.assert_array_equal(first.predict(X), two_workers.predict(X))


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
## Neural networks with an l2 or l1 penalty
###############################################################################


def test_nn_grids_are_table_b2_with_seven_lambdas():
    """Table B2's (lr, epochs) pairs; log(lambda) in [-2, 1] at 7 points (Appendix B.8)."""
    assert models.NN_L2_GRID["lr_epochs"] == ((0.1, 5), (0.01, 50), (0.0025, 200))
    assert models.NN_L1_GRID["lr_epochs"] == ((0.4, 1), (0.08, 5), (0.02, 20))
    for grid in (models.NN_L2_GRID, models.NN_L1_GRID):
        np.testing.assert_allclose(grid["log_lambda"], np.linspace(-2, 1, 7))
    assert (models.NN_HIDDEN, models.NN_BATCH_SIZE) == (4, 16)


def test_nn_initialization_follows_pytorch_bounds():
    """Weights and biases of each layer lie in +-1/sqrt(fan_in), like torch.nn.Linear."""
    params = models.init_net(16, 4, np.random.default_rng(0))
    assert params["W1"].shape == (16, 4) and params["w2"].shape == (4,)
    for name, fan_in in [("W1", 16), ("b1", 16), ("w2", 4), ("b2", 4)]:
        assert np.all(np.abs(params[name]) <= 1 / np.sqrt(fan_in))


def _penalized_loss(params, X, y, lam, penalty):
    """Mean squared error plus the weight penalty, for one network."""
    stacked = {name: np.asarray(value)[None] for name, value in params.items()}
    mse = np.mean((models.net_forward(stacked, X)[0] - y) ** 2)
    norm = np.sum if penalty == "l2" else (lambda w: np.sum(np.abs(w)))
    weights = (
        (params["W1"] ** 2, params["w2"] ** 2)
        if penalty == "l2"
        else (params["W1"], params["w2"])
    )
    return mse + lam * sum(norm(w) for w in weights)


@pytest.mark.parametrize("penalty", ["l2", "l1"])
def test_nn_sgd_step_follows_the_gradient_of_the_penalized_loss(penalty):
    """One full-batch SGD step moves every parameter by -lr times the numerical gradient."""
    rng = np.random.default_rng(1)
    X, y = rng.standard_normal((12, 5)), rng.standard_normal(12)
    lam, lr, seed = 0.3, 1e-6, 7
    start = models.init_net(5, 4, np.random.default_rng(seed))
    after = models.train_nets(
        X, y, [lam], lr, 1, penalty, np.random.default_rng(seed), batch_size=12
    )
    for name, value in start.items():
        flat = np.asarray(value, dtype=float).ravel()
        moved = np.asarray(after[name][0]).ravel()
        for idx in range(flat.size):
            bumped = {k: np.array(v, dtype=float) for k, v in start.items()}
            np.put(bumped[name], idx, flat[idx] + 1e-6)
            up = _penalized_loss(bumped, X, y, lam, penalty)
            np.put(bumped[name], idx, flat[idx] - 1e-6)
            down = _penalized_loss(bumped, X, y, lam, penalty)
            numerical = (up - down) / 2e-6
            assert (flat[idx] - moved[idx]) / lr == pytest.approx(numerical, abs=1e-5)


@pytest.mark.parametrize("penalty", ["l2", "l1"])
def test_nn_larger_lambda_shrinks_the_weights(penalty):
    """With everything else fixed, a larger penalty leaves smaller weights."""
    X, y = _regression_data()
    params = models.train_nets(
        X, y, [0.01, 1.0], 0.01, 50, penalty, np.random.default_rng(0)
    )
    size = np.abs(params["W1"]).sum(axis=(1, 2)) + np.abs(params["w2"]).sum(axis=1)
    assert size[1] < size[0]


def test_nn_rejects_an_unknown_penalty():
    X, y = _regression_data()
    with pytest.raises(ValueError, match="penalty"):
        models.train_nets(X, y, [1.0], 0.01, 1, "l0", np.random.default_rng(0))


@pytest.mark.parametrize("penalty", ["l2", "l1"])
def test_nn_picks_a_grid_candidate_and_is_reproducible(penalty):
    """The chosen (lr, epochs, lambda) lie in the grid, lambda_ is reported, and seeds repeat."""
    X, y = _regression_data()
    grid = models.NN_L2_GRID if penalty == "l2" else models.NN_L1_GRID
    first = models.PenalizedNet(penalty, 4).fit(X, y)
    again = models.PenalizedNet(penalty, 4).fit(X, y)
    params = first.best_params_
    assert (params["lr"], params["epochs"]) in grid["lr_epochs"]
    assert np.isclose(grid["log_lambda"], params["log_lambda"]).any()
    assert first.lambda_ == pytest.approx(np.exp(params["log_lambda"]))
    np.testing.assert_array_equal(first.predict(X), again.predict(X))


@pytest.mark.parametrize("penalty", ["l2", "l1"])
def test_nn_raises_when_the_retrained_network_diverges(penalty):
    """A network that diverges when retrained on the window raises; it does not forecast NaN."""
    X, y = _regression_data()
    diverging = {"lr_epochs": ((1e3, 5),), "log_lambda": (0.0,)}
    with pytest.raises(FloatingPointError, match="diverged"):
        models.PenalizedNet(penalty, 0, grid=diverging).fit(X, y)


###############################################################################
## Every nonlinear model learns a strong signal through the engine
###############################################################################

SMALL_NN_GRID = {"lr_epochs": ((0.01, 50),), "log_lambda": (-2.0, 0.0)}


@pytest.mark.parametrize(
    "model",
    [
        models.SubbaggedForest(
            0, grid=SMALL_RF_GRID, n_trees=50, cv_trees=10, n_jobs=1
        ),
        models.TunedGBRT(0, grid=SMALL_GBRT_GRID),
        models.PenalizedNet("l2", 0, grid=SMALL_NN_GRID),
        models.PenalizedNet("l1", 0, grid=SMALL_NN_GRID),
    ],
    ids=["RF", "GBRT", "NN_l2", "NN_l1"],
)
def test_models_learn_a_strong_signal_out_of_sample(model):
    """With y_t = 2 x1_{t-1} + noise, each model beats the prevailing mean by a wide margin."""
    out = ew.run(
        _strong_signal_panel(), model, "1990", target="y",
        predictors=["x1", "x2"], first_train="1948", end="2021",
    )  # fmt: skip
    assert ew.r2oos(out) > STRONG_SIGNAL_MIN_R2OOS


@pytest.mark.parametrize("method", ["ridge", "lasso"])
def test_glmnet_cv_forecasts_with_penalized_fit_cv(method):
    """Ridge and Lasso forecast with penalized.fit_cv's coefficients and keep its lambda."""
    import penalized

    X, y = _regression_data()
    model = models.GlmnetCV(method, random_state=3).fit(X, y)
    fit = penalized.fit_cv(X, y, method, folds="random", n_folds=10, seed=3)
    np.testing.assert_allclose(model.predict(X), fit.intercept + X @ fit.coef)
    assert model.lambda_ == fit.lambda_hat
    assert model.n_selected_ == fit.n_nonzero
