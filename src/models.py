"""Forecasting models for the Finance 1 replication (Table 2 of Shen & Xiu, 2024).

Every model follows the interface ``expanding_window.run`` expects: ``fit(X, y)``
returns the fitted model, ``predict(X)`` returns one forecast per row, and every
model keeps an unpenalized intercept. Inputs arrive already standardized with
the training window's moments.

Models so far:

- ``MinNormOLS``: OLS / "Ridgeless" (Table 2, column OLS/Ridgeless).
- ``SubbaggedForest``: random forest by subbagging (Table 2, column RF).
- ``TunedGBRT``: gradient-boosted regression trees (Table 2, column GBRT).

Ridge and Lasso (through ``penalized.py``) and the two neural networks are
added in later pull requests (team plan, Section 2.3).

Tuning. The tree models choose their hyperparameters inside each training
window by 10-fold cross-validation with random folds (Online Appendix B; our
Appendix B.8), minimizing the squared forecast error. ``random_state`` sets
the folds and the tree randomness, so ``run_finance1.py`` can repeat a model
under many seeds (Appendix B.6(2)).

Grids (paper's Table B2 for Finance 1, and our choices, Appendix B.8). The
paper gives ranges, not grid points:

- RF: 500 trees; depth 1-20; features per split 1-15; sample share 0.05-1,
  drawn without replacement (subbagging). The full integer grid with 500
  trees, 10-fold CV, 57 windows and 50 seeds is too expensive, so we use the
  coarse grid ``RF_GRID`` below, which spans the same ranges (endpoints
  included), and score it with ``RF_CV_TREES`` trees per candidate; the
  chosen candidate is refit with 500 trees. The grid was fixed from run time
  alone, before any RF result was computed.
- GBRT: depth 1-5; trees 1-10; learning rate in {0.01, 0.02, 0.05, 0.1, 0.2,
  0.5, 1}. This grid is small enough to use in full: every number of trees is
  scored from one fit per (depth, learning rate) with ``staged_predict``.
"""

import itertools

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import BaggingRegressor, GradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor

CV_FOLDS = 10

## Random forest (subbagging): coarse grid spanning Table B2's ranges, endpoints
## included. Fixed from run time alone (about 3 s per window with 50 CV trees,
## against about 15 s for a 4 x 4 x 4 grid with 100), before any RF result.
RF_N_TREES = 500
RF_CV_TREES = 50
RF_GRID = {
    "max_depth": (1, 5, 20),
    "max_features": (1, 8, 15),
    "sample_share": (0.05, 0.3, 1.0),
}

## GBRT: Table B2's grid in full.
GBRT_GRID = {
    "max_depth": (1, 2, 3, 4, 5),
    "learning_rate": (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0),
    "max_trees": 10,
}


def cv_splits(n_obs, random_state, n_folds=CV_FOLDS):
    """Random K-fold splits of a training window (fewer folds if it is tiny)."""
    folds = min(n_folds, n_obs)
    kfold = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    return list(kfold.split(np.arange(n_obs)))


class MinNormOLS:
    """Least squares with an intercept; the minimum-norm solution when X is rank deficient.

    In Finance 1 the first window has 17 observations for 16 predictors plus an
    intercept, and two predictors are exact linear combinations of others
    (d/e = d/p - e/p and tms = lty - tbl). ``numpy.linalg.lstsq`` then returns
    the minimum-norm coefficients, which is the "Ridgeless" limit of Ridge as
    the penalty goes to zero (Appendix B.4).

    Because the predictors are centred in the training window, the intercept
    column is orthogonal to them: the intercept equals the training mean of y,
    and the minimum-norm choice only affects the slopes.
    """

    def fit(self, X, y):
        """Fit [1, X] @ beta = y by minimum-norm least squares."""
        X = np.asarray(X, dtype=float)
        design = np.column_stack([np.ones(len(X)), X])
        beta = np.linalg.lstsq(design, np.asarray(y, dtype=float), rcond=None)[0]
        self.intercept_, self.coef_ = beta[0], beta[1:]
        self.n_selected_ = int(np.count_nonzero(self.coef_))
        return self

    def predict(self, X):
        """Forecast intercept + X @ coef."""
        return self.intercept_ + np.asarray(X, dtype=float) @ self.coef_


###############################################################################
## Random forest by subbagging
###############################################################################


def make_subbagged_forest(
    max_depth, max_features, sample_share, n_obs, n_predictors, n_trees, random_state
):
    """Bagged regression trees on subsamples drawn WITHOUT replacement.

    ``max_features`` is the number of predictors tried at each split (capped at
    the number available). ``sample_share`` of the ``n_obs`` rows is drawn for
    each tree, at least one row, so tiny windows still work.
    """
    tree = DecisionTreeRegressor(
        max_depth=max_depth, max_features=min(max_features, n_predictors)
    )
    return BaggingRegressor(
        estimator=tree,
        n_estimators=n_trees,
        max_samples=max(1, round(sample_share * n_obs)),
        bootstrap=False,  # subbagging: subsamples without replacement
        random_state=random_state,
    )


def _forest_cv_error(params, X, y, splits, n_trees, random_state):
    """Sum of squared CV errors of one forest candidate over all folds."""
    sse = 0.0
    for train, valid in splits:
        forest = make_subbagged_forest(
            **params,
            n_obs=len(train),
            n_predictors=X.shape[1],
            n_trees=n_trees,
            random_state=random_state,
        ).fit(X[train], y[train])
        sse += float(np.sum((y[valid] - forest.predict(X[valid])) ** 2))
    return sse


class SubbaggedForest:
    """Random forest by subbagging, tuned by 10-fold CV in each window (Table B2).

    Subbagging (subsamples without replacement) is the paper's RF: LeJeune et
    al. (2020) show its risk matches Ridge's in linear models, which is why RF
    is the nonlinear "shrinkage" method that should beat GBRT under weak signals.
    """

    def __init__(
        self,
        random_state=0,
        grid=RF_GRID,
        n_trees=RF_N_TREES,
        cv_trees=RF_CV_TREES,
        n_folds=CV_FOLDS,
        n_jobs=-1,
    ):
        self.random_state = random_state
        self.grid = grid
        self.n_trees = n_trees
        self.cv_trees = cv_trees
        self.n_folds = n_folds
        self.n_jobs = n_jobs

    def candidates(self):
        """Every (max_depth, max_features, sample_share) combination in the grid."""
        keys = list(self.grid)
        return [
            dict(zip(keys, values)) for values in itertools.product(*self.grid.values())
        ]

    def fit(self, X, y):
        """Pick the candidate with the lowest CV error, then refit it with n_trees trees."""
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        splits = cv_splits(len(y), self.random_state, self.n_folds)
        candidates = self.candidates()
        errors = Parallel(n_jobs=self.n_jobs)(
            delayed(_forest_cv_error)(
                params, X, y, splits, self.cv_trees, self.random_state
            )
            for params in candidates
        )
        self.best_params_ = candidates[int(np.argmin(errors))]
        self.forest_ = make_subbagged_forest(
            **self.best_params_,
            n_obs=len(y),
            n_predictors=X.shape[1],
            n_trees=self.n_trees,
            random_state=self.random_state,
        ).fit(X, y)
        return self

    def predict(self, X):
        """Average of the trees' forecasts."""
        return self.forest_.predict(np.asarray(X, dtype=float))


###############################################################################
## Gradient-boosted regression trees
###############################################################################


def gbrt_cv_errors(X, y, splits, depths, learning_rates, max_trees, random_state):
    """CV squared error for every (depth, learning rate, number of trees) in the grid.

    One boosting fit per (depth, learning rate, fold) scores all 1..max_trees
    trees at once through ``staged_predict``, which is identical to refitting
    with each number of trees. Returns an array indexed [depth, rate, trees - 1].
    """
    sse = np.zeros((len(depths), len(learning_rates), max_trees))
    for (i, depth), (j, rate) in itertools.product(
        enumerate(depths), enumerate(learning_rates)
    ):
        for train, valid in splits:
            booster = GradientBoostingRegressor(
                n_estimators=max_trees,
                max_depth=depth,
                learning_rate=rate,
                random_state=random_state,
            ).fit(X[train], y[train])
            for k, forecast in enumerate(booster.staged_predict(X[valid])):
                sse[i, j, k] += float(np.sum((y[valid] - forecast) ** 2))
    return sse


class TunedGBRT:
    """Gradient boosting tuned over depth, number of trees and learning rate (Table B2).

    Boosting fits trees to residuals and keeps the few splits that explain the
    most, so it behaves like a sparse "selection" method: the paper expects it
    to lose to RF under weak signals, as Lasso loses to Ridge.
    """

    def __init__(self, random_state=0, grid=GBRT_GRID, n_folds=CV_FOLDS):
        self.random_state = random_state
        self.grid = grid
        self.n_folds = n_folds

    def fit(self, X, y):
        """Pick (depth, rate, trees) with the lowest CV error, then refit on the window."""
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        depths = self.grid["max_depth"]
        rates = self.grid["learning_rate"]
        max_trees = self.grid["max_trees"]
        splits = cv_splits(len(y), self.random_state, self.n_folds)
        sse = gbrt_cv_errors(X, y, splits, depths, rates, max_trees, self.random_state)
        i, j, k = np.unravel_index(int(np.argmin(sse)), sse.shape)
        self.best_params_ = {
            "max_depth": depths[i],
            "learning_rate": rates[j],
            "n_estimators": k + 1,
        }
        self.booster_ = GradientBoostingRegressor(
            **self.best_params_, random_state=self.random_state
        ).fit(X, y)
        return self

    def predict(self, X):
        """Boosted forecast (starts from the training mean, like an intercept)."""
        return self.booster_.predict(np.asarray(X, dtype=float))
