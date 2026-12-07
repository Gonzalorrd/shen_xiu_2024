"""Forecasting models for the Finance 1 replication (Table 2 of Shen & Xiu, 2024).

Every model follows the interface ``expanding_window.run`` expects: ``fit(X, y)``
returns the fitted model, ``predict(X)`` returns one forecast per row, and every
model keeps an unpenalized intercept. Inputs arrive already standardized with
the training window's moments.

Models so far:

- ``MinNormOLS``: OLS / "Ridgeless" (Table 2, column OLS/Ridgeless).
- ``SubbaggedForest``: random forest by subbagging (Table 2, column RF).
- ``TunedGBRT``: gradient-boosted regression trees (Table 2, column GBRT).
- ``PenalizedNet``: one-hidden-layer neural network with an l2 or l1 penalty
  (Table 2, columns NN(l2) and NN(l1)).

Ridge and Lasso (through ``penalized.py``) are added in a later pull request
(team plan, Section 2.3).

Tuning. The tree models and the networks choose their hyperparameters inside each training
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
- NN(l2): architecture 16-4-1, batch 16, plain SGD; (lr, epochs) in {(0.1, 5),
  (0.01, 50), (0.0025, 200)}; log(lambda) in [-2, 1].
- NN(l1): same architecture; (lr, epochs) in {(0.4, 1), (0.08, 5), (0.02, 20)};
  log(lambda) in [-2, 1].
  As pre-registered (Appendix B.8), the lambda grid has 7 evenly spaced points
  in natural log; the network uses ReLU, PyTorch's default initialization, no
  dropout, no batch normalization and no early stopping (paper, Section 3.2.2).
"""

import itertools

import numpy as np
from joblib import Parallel, delayed
from sklearn import config_context
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor

CV_FOLDS = 10

## Random forest (subbagging): coarse grid spanning Table B2's ranges, endpoints
## included. Fixed from run time alone, before any RF result was computed.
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

## Neural networks: Table B2's architecture, batch size and (lr, epochs) pairs;
## 7 evenly spaced log(lambda) points in [-2, 1] (Appendix B.8).
NN_HIDDEN = 4
NN_BATCH_SIZE = 16
NN_LOG_LAMBDAS = tuple(float(v) for v in np.linspace(-2.0, 1.0, 7))
NN_L2_GRID = {
    "lr_epochs": ((0.1, 5), (0.01, 50), (0.0025, 200)),
    "log_lambda": NN_LOG_LAMBDAS,
}
NN_L1_GRID = {
    "lr_epochs": ((0.4, 1), (0.08, 5), (0.02, 20)),
    "log_lambda": NN_LOG_LAMBDAS,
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


def subsample_size(sample_share, n_obs):
    """Rows per tree: ``sample_share`` of the window, at least one row."""
    return max(1, round(sample_share * n_obs))


def fit_subbagged_trees(X, y, max_depth, max_features, sample_share, n_trees, rng):
    """Grow ``n_trees`` regression trees, each on its own subsample drawn WITHOUT replacement.

    Each tree is scikit-learn's ``DecisionTreeRegressor`` (CART) with
    ``max_depth`` and ``max_features`` predictors tried at each split (capped
    at the number available), fit on ``subsample_size`` distinct rows. This is
    what ``BaggingRegressor(bootstrap=False)`` does, written as a plain loop
    for speed: with 17-73 rows a tree takes microseconds to grow, and almost
    all of the cost was scikit-learn re-checking the same inputs and settings
    for every tree. ``X`` is converted once to float32 (what the trees use
    internally anyway) and the checks are skipped; the trees are identical.
    """
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.ascontiguousarray(y, dtype=np.float64)
    n_obs = len(y)
    size = subsample_size(sample_share, n_obs)
    features = min(max_features, X.shape[1])
    trees = []
    with config_context(skip_parameter_validation=True, assume_finite=True):
        for tree_seed in rng.integers(np.iinfo(np.int32).max, size=n_trees):
            rows = rng.permutation(n_obs)[:size]  # without replacement
            tree = DecisionTreeRegressor(
                max_depth=max_depth, max_features=features, random_state=int(tree_seed)
            )
            trees.append(tree.fit(X[rows], y[rows], check_input=False))
    return trees


def predict_trees(trees, X):
    """Average forecast of a list of fitted trees."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    # One output per row; reshape because the array's trailing axes vary across
    # scikit-learn versions.
    return np.mean([tree.tree_.predict(X).reshape(len(X)) for tree in trees], axis=0)


def _forest_cv_error(params, X, y, splits, n_trees, seed):
    """Sum of squared CV errors of one forest candidate over all folds."""
    rng = np.random.default_rng(seed)
    sse = 0.0
    for train, valid in splits:
        trees = fit_subbagged_trees(
            X[train], y[train], **params, n_trees=n_trees, rng=rng
        )
        sse += float(np.sum((y[valid] - predict_trees(trees, X[valid])) ** 2))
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
        # One independent random stream per candidate and one for the refit, so
        # results do not depend on n_jobs.
        seeds = np.random.SeedSequence(self.random_state).spawn(len(candidates) + 1)
        errors = Parallel(n_jobs=self.n_jobs)(
            delayed(_forest_cv_error)(params, X, y, splits, self.cv_trees, seed)
            for params, seed in zip(candidates, seeds)
        )
        self.best_params_ = candidates[int(np.argmin(errors))]
        self.trees_ = fit_subbagged_trees(
            X, y, **self.best_params_, n_trees=self.n_trees,
            rng=np.random.default_rng(seeds[-1]),
        )  # fmt: skip
        return self

    def predict(self, X):
        """Average of the trees' forecasts."""
        return predict_trees(self.trees_, X)


###############################################################################
## Gradient-boosted regression trees
###############################################################################


def gbrt_cv_errors(X, y, splits, depths, learning_rates, max_trees, random_state):
    """CV squared error for every (depth, learning rate, number of trees) in the grid.

    One boosting fit per (depth, learning rate, fold) scores all 1..max_trees
    trees at once through ``staged_predict``, which is identical to refitting
    with each number of trees. Returns an array indexed [depth, rate, trees - 1].
    scikit-learn's re-validation of the same settings on every fit is skipped
    for speed; the fits themselves are unchanged.
    """
    sse = np.zeros((len(depths), len(learning_rates), max_trees))
    grid = itertools.product(enumerate(depths), enumerate(learning_rates))
    with config_context(skip_parameter_validation=True, assume_finite=True):
        for (i, depth), (j, rate) in grid:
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


###############################################################################
## Neural networks with an l2 or l1 penalty
###############################################################################


def init_net(n_inputs, hidden, rng):
    """PyTorch's default initialization for two linear layers.

    ``torch.nn.Linear`` draws weights and biases from U(-1/sqrt(fan_in),
    1/sqrt(fan_in)), where fan_in is the layer's number of inputs.
    """
    bound_in, bound_hidden = 1 / np.sqrt(n_inputs), 1 / np.sqrt(hidden)
    return {
        "W1": rng.uniform(-bound_in, bound_in, (n_inputs, hidden)),
        "b1": rng.uniform(-bound_in, bound_in, hidden),
        "w2": rng.uniform(-bound_hidden, bound_hidden, hidden),
        "b2": rng.uniform(-bound_hidden, bound_hidden),
    }


def net_forward(params, X):
    """Forecasts of a stack of networks: one row per network, one column per row of X."""
    hidden = np.maximum(
        np.einsum("np,kph->knh", X, params["W1"]) + params["b1"][:, None], 0
    )
    return np.einsum("knh,kh->kn", hidden, params["w2"]) + params["b2"][:, None]


def train_nets(
    X, y, lambdas, lr, epochs, penalty, rng, hidden=NN_HIDDEN, batch_size=NN_BATCH_SIZE
):
    """Train one network per lambda by plain mini-batch SGD; returns the stacked weights.

    Each network minimizes, batch by batch, the mean squared error plus
    ``lambda * sum(w**2)`` (l2) or ``lambda * sum(|w|)`` (l1) over the weights
    of both layers; biases are not penalized, so the intercept stays free. The
    paper does not write this loss. PyTorch's ``weight_decay=lambda`` would
    amount to ``(lambda / 2) * sum(w**2)``, half our l2 penalty for the same
    lambda (a shift of ln 2 in log(lambda)); PyTorch has no l1 weight decay, so
    only NN(l2) is concerned. We keep the loss as first written and document
    the choice (Appendix B.8; the report's Appendix C). All networks share the
    same initial weights and batch order, so they differ only in lambda. Written in NumPy rather than PyTorch: for a 16-4-1 network
    and plain SGD the arithmetic is the same, and training every lambda at once
    is much faster than PyTorch's per-step overhead.
    """
    n_obs = len(y)
    k = len(lambdas)
    lam = np.asarray(lambdas, dtype=float)
    start = init_net(X.shape[1], hidden, rng)
    params = {
        name: np.repeat(np.asarray(value)[None], k, axis=0)
        for name, value in start.items()
    }
    if penalty not in ("l2", "l1"):
        raise ValueError(f"penalty must be 'l2' or 'l1', not {penalty!r}")

    def penalty_grad(w, lam_w):
        """Gradient of lambda * sum(w**2), or a subgradient of lambda * sum(|w|)."""
        return 2 * lam_w * w if penalty == "l2" else lam_w * np.sign(w)

    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(epochs):
            order = rng.permutation(n_obs)
            for first in range(0, n_obs, batch_size):
                rows = order[first : first + batch_size]
                xb, yb = X[rows], y[rows]
                pre = np.einsum("bp,kph->kbh", xb, params["W1"]) + params["b1"][:, None]
                act = np.maximum(pre, 0)
                out = np.einsum("kbh,kh->kb", act, params["w2"]) + params["b2"][:, None]
                g_out = 2 * (out - yb) / len(rows)  # d(mean squared error)/d(out)
                g_pre = g_out[:, :, None] * params["w2"][:, None, :] * (pre > 0)
                grads = {
                    "W1": np.einsum("bp,kbh->kph", xb, g_pre)
                    + penalty_grad(params["W1"], lam[:, None, None]),
                    "b1": g_pre.sum(axis=1),
                    "w2": np.einsum("kb,kbh->kh", g_out, act)
                    + penalty_grad(params["w2"], lam[:, None]),
                    "b2": g_out.sum(axis=1),
                }
                params = {
                    name: value - lr * grads[name] for name, value in params.items()
                }
    return params


class PenalizedNet:
    """One-hidden-layer ReLU network with an l2 or l1 weight penalty (Table B2).

    In each window, 10-fold CV chooses the (lr, epochs) pair and lambda; the
    chosen network is then retrained on the whole window. A network whose
    training diverges gets an infinite CV error, so it is never chosen. The
    retraining uses a different batch order, so it is checked too: if it
    diverges, ``fit`` raises rather than leave ``predict`` returning NaN, which
    ``expanding_window.r2oos`` would skip without a word. Under
    the paper's theory, NN(l2) behaves like Ridge (dense shrinkage) and NN(l1)
    like Lasso (sparse selection), so NN(l2) should win under weak signals.
    """

    def __init__(self, penalty="l2", random_state=0, grid=None, n_folds=CV_FOLDS):
        self.penalty = penalty
        self.random_state = random_state
        self.grid = grid
        self.n_folds = n_folds

    def _grid(self):
        if self.grid is not None:
            return self.grid
        return NN_L2_GRID if self.penalty == "l2" else NN_L1_GRID

    def fit(self, X, y):
        """Pick (lr, epochs, lambda) with the lowest CV error, then retrain on the window."""
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        grid = self._grid()
        pairs = grid["lr_epochs"]
        lambdas = np.exp(np.asarray(grid["log_lambda"], dtype=float))
        rng = np.random.default_rng(self.random_state)
        splits = cv_splits(len(y), self.random_state, self.n_folds)
        sse = np.zeros((len(pairs), len(lambdas)))
        for i, (lr, epochs) in enumerate(pairs):
            for train, valid in splits:
                params = train_nets(
                    X[train], y[train], lambdas, lr, epochs, self.penalty, rng
                )
                with np.errstate(over="ignore", invalid="ignore"):
                    errors = (net_forward(params, X[valid]) - y[valid]) ** 2
                sse[i] += errors.sum(axis=1)
        sse[~np.isfinite(sse)] = np.inf
        i, j = np.unravel_index(int(np.argmin(sse)), sse.shape)
        lr, epochs = pairs[i]
        self.best_params_ = {
            "lr": lr,
            "epochs": epochs,
            "log_lambda": float(np.log(lambdas[j])),
        }
        self.lambda_ = float(lambdas[j])
        self.params_ = train_nets(X, y, [self.lambda_], lr, epochs, self.penalty, rng)
        if not all(np.isfinite(value).all() for value in self.params_.values()):
            raise FloatingPointError(
                f"NN({self.penalty}) diverged when retrained on the whole window "
                f"(lr={lr}, epochs={epochs}, log(lambda)={np.log(self.lambda_):.2f})."
            )
        return self

    def predict(self, X):
        """Forecast of the retrained network."""
        return net_forward(self.params_, np.asarray(X, dtype=float))[0]


###############################################################################
## Ridge and Lasso (glmnet conventions, through penalized.py)
###############################################################################


class GlmnetCV:
    """Ridge or Lasso with lambda chosen by 10-fold random CV (glmnet's lambda.min).

    A thin adapter: ``penalized.fit_cv`` does the work (glmnet standardization,
    glmnet's lambda path, unpenalized intercept); this class gives it the
    ``fit``/``predict`` interface of the engine and records the chosen lambda
    and the number of non-zero coefficients for the forecast table.
    """

    def __init__(self, method="ridge", random_state=0, n_folds=CV_FOLDS):
        self.method = method
        self.random_state = random_state
        self.n_folds = n_folds

    def fit(self, X, y):
        """Choose lambda by CV on the window, then refit on the whole window."""
        import penalized

        n_folds = min(self.n_folds, len(y))
        fit = penalized.fit_cv(
            X, y, self.method, folds="random", n_folds=n_folds, seed=self.random_state
        )
        self.coef_, self.intercept_ = fit.coef, fit.intercept
        self.lambda_, self.n_selected_ = fit.lambda_hat, fit.n_nonzero
        return self

    def predict(self, X):
        """Linear forecast on the original scale of X."""
        return self.intercept_ + np.asarray(X, dtype=float) @ self.coef_
