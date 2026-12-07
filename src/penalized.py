"""Ridge and Lasso with glmnet conventions: standardization, lambda path, solvers.

Everyone on the team fits penalized regressions through this module so that all
results use the same conventions as R's glmnet, which the paper used.

Objective, for a penalty level ``lam`` (glmnet's ``lambda``), with the columns of
X standardized and an unpenalized intercept:

    (1 / 2n) * ||y - b0 - X b||^2  +  lam * penalty(b)

    ridge: penalty(b) = 0.5 * ||b||_2^2        lasso: penalty(b) = ||b||_1

Coefficients are returned on the ORIGINAL scale of X, so ``intercept + X @ coef``
predicts y for any new X.

Two layers:
  - ``fit_path``: fits at given lambdas (``lambda_path`` builds glmnet's grid).
  - ``fit_cv``: picks lambda by K-fold cross-validation (the lambda with the
    smallest CV error, glmnet's ``lambda.min``) and refits on all the data. Folds
    follow ``cv.glmnet``: each builds its own path and is read at the full-sample
    lambdas by interpolation (``fit_cv``, ``interpolate_path``).
    ``make_folds`` builds random, blocked, or blocked-with-embargo folds.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import enet_path

N_LAMBDAS = 100
# glmnet's default for the smallest lambda, as a fraction of lambda_max.
LAMBDA_MIN_RATIO_N_GT_P = 1e-4
LAMBDA_MIN_RATIO_N_LE_P = 1e-2
# glmnet cannot divide by alpha = 0 to find lambda_max for Ridge, so it uses
# alpha = 0.001 there. We copy that so our Ridge path matches glmnet's.
RIDGE_ALPHA_FOR_LAMBDA_MAX = 1e-3
LASSO_SOLVER_TOL = 1e-10
LASSO_SOLVER_MAX_ITER = 100_000
# A coefficient counts as non-zero only above this fraction of the scale of y (its
# standardized value, in units of sd(y)). At lambda_max the Lasso solution is zero up
# to rounding (about 1e-17, which differs by library version), so an exact != 0 test
# would count that residue. Same "within machine precision" idea as the paper's zeros.
NONZERO_TOL = 1e-10

METHODS = ("ridge", "lasso")


@dataclass
class PathFit:
    """Fits along a lambda path.

    coefs:      (n_lambdas, p) coefficients on the original scale of X
    intercepts: (n_lambdas,) intercepts
    lambdas:    (n_lambdas,) penalty levels, largest first
    n_nonzero:  (n_lambdas,) number of non-zero coefficients at each lambda, where
                non-zero means above machine precision (see ``NONZERO_TOL``)
    """

    coefs: np.ndarray
    intercepts: np.ndarray
    lambdas: np.ndarray
    n_nonzero: np.ndarray


def _check_method(method):
    """Raise a clear error for a method other than 'ridge' or 'lasso'."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")


def standardize_columns(X):
    """Center each column and divide by its standard deviation (1/n version).

    Returns (X_standardized, column_means, column_scales). glmnet scales by the
    1/n standard deviation, so every standardized column has mean square 1.
    """
    X = np.asarray(X, dtype=float)
    means = X.mean(axis=0)
    centered = X - means
    scales = np.sqrt((centered**2).mean(axis=0))
    if np.any(scales == 0):
        raise ValueError("X has a constant column; drop it before fitting")
    return centered / scales, means, scales


def default_lambda_min_ratio(n_obs, n_features):
    """glmnet's rule: 1e-2 only when there are fewer observations than predictors
    (``ifelse(nobs < nvars, 0.01, 1e-04)``), so n == p gets 1e-4."""
    return LAMBDA_MIN_RATIO_N_LE_P if n_obs < n_features else LAMBDA_MIN_RATIO_N_GT_P


def lambda_max(X, y, method):
    """Smallest lambda at which every Lasso coefficient is zero.

    For Ridge no lambda gives exact zeros, so we copy glmnet and use the Lasso
    formula with alpha = 0.001, which makes the first Ridge fit nearly zero.
    """
    _check_method(method)
    X_std, _, _ = standardize_columns(X)
    y_centered = np.asarray(y, dtype=float) - np.mean(y)
    n_obs = X_std.shape[0]
    largest_gradient = np.max(np.abs(X_std.T @ y_centered)) / n_obs
    alpha = 1.0 if method == "lasso" else RIDGE_ALPHA_FOR_LAMBDA_MAX
    return largest_gradient / alpha


def lambda_path(X, y, method, n_lambdas=N_LAMBDAS, lambda_min_ratio=None):
    """Log-spaced lambdas from lambda_max down to ratio * lambda_max (descending)."""
    n_obs, n_features = np.shape(X)
    if lambda_min_ratio is None:
        lambda_min_ratio = default_lambda_min_ratio(n_obs, n_features)
    top = lambda_max(X, y, method)
    if top <= 0:
        raise ValueError("lambda_max is 0: y is constant or uncorrelated with X")
    return np.exp(np.linspace(np.log(top), np.log(top * lambda_min_ratio), n_lambdas))


def _ridge_path_standardized(X_std, y_centered, lambdas):
    """Exact Ridge solutions on standardized data, all lambdas from one SVD.

    With X = U S V', the solution is b = V diag(s / (s^2 + n * lam / sd_y)) U' y.
    glmnet standardizes y by its 1/n standard deviation and reports lambda on the
    original scale, so for Ridge the effective penalty is lam / sd_y. Lasso is
    unaffected, because its soft-threshold rescales together with y.
    """
    n_obs = X_std.shape[0]
    y_scale = np.sqrt(np.mean(y_centered**2))
    U, singular, Vt = np.linalg.svd(X_std, full_matrices=False)
    projected = U.T @ y_centered
    shrink = singular[None, :] / (
        singular[None, :] ** 2 + n_obs * lambdas[:, None] / y_scale
    )
    return (shrink * projected[None, :]) @ Vt


def _lasso_path_standardized(X_std, y_centered, lambdas):
    """Lasso solutions on standardized data by coordinate descent (scikit-learn).

    scikit-learn's ``alpha`` with ``l1_ratio=1`` is exactly glmnet's lambda for
    alpha = 1, because both minimize (1/2n)||y - Xb||^2 + lam ||b||_1.
    """
    _, coefs, _ = enet_path(
        X_std,
        y_centered,
        l1_ratio=1.0,
        alphas=lambdas,
        tol=LASSO_SOLVER_TOL,
        max_iter=LASSO_SOLVER_MAX_ITER,
    )
    return coefs.T


def fit_path(X, y, method, lambdas):
    """Fit Ridge or Lasso at every lambda in ``lambdas`` (any order).

    Returns a PathFit with coefficients on the original scale of X, in the same
    order as ``lambdas``.
    """
    _check_method(method)
    lambdas = np.atleast_1d(np.asarray(lambdas, dtype=float))
    # The Lasso solver (scikit-learn) sorts lambdas from largest to smallest, so solve
    # in that order and put the rows back in the caller's order.
    order = np.argsort(-lambdas, kind="stable")
    y = np.asarray(y, dtype=float)
    X_std, col_means, col_scales = standardize_columns(X)
    y_mean = y.mean()
    y_centered = y - y_mean

    solver = _ridge_path_standardized if method == "ridge" else _lasso_path_standardized
    coefs_std = np.empty((len(lambdas), X_std.shape[1]))
    coefs_std[order] = solver(X_std, y_centered, lambdas[order])

    coefs = coefs_std / col_scales[None, :]
    intercepts = y_mean - coefs @ col_means
    nonzero_threshold = NONZERO_TOL * y_centered.std()
    return PathFit(
        coefs=coefs,
        intercepts=intercepts,
        lambdas=lambdas,
        n_nonzero=(np.abs(coefs_std) > nonzero_threshold).sum(axis=1),
    )


###########################
## Cross-validation
###########################
FOLD_SCHEMES = ("random", "blocked", "blocked_embargo")
N_FOLDS = 10


@dataclass
class CVFit:
    """Result of ``fit_cv``.

    coef:                  (p,) coefficients at lambda_hat, original scale of X
    intercept:             intercept at lambda_hat
    lambda_hat:            the lambda chosen by cross-validation
    lambdas:               (n_lambdas,) the path searched, largest first
    cv_mean:               (n_lambdas,) cross-validated mean squared error
    n_nonzero:             number of non-zero coefficients at lambda_hat
    selected_first_lambda: True if CV chose the first (largest) lambda
    """

    coef: np.ndarray
    intercept: float
    lambda_hat: float
    lambdas: np.ndarray
    cv_mean: np.ndarray
    n_nonzero: int
    selected_first_lambda: bool


def make_folds(n_obs, scheme="random", n_folds=N_FOLDS, seed=None, embargo=0):
    """Build cross-validation folds as a list of (train_idx, validation_idx).

    random:          shuffled rows split into n_folds near-equal groups (glmnet).
    blocked:         n_folds contiguous blocks in row (time) order.
    blocked_embargo: like blocked, but the ``embargo`` rows next to each side of
                     the validation block are dropped from training, so a target
                     that overlaps its neighbours cannot leak across the split.
    """
    if scheme not in FOLD_SCHEMES:
        raise ValueError(f"scheme must be one of {FOLD_SCHEMES}, got {scheme!r}")
    if not 2 <= n_folds <= n_obs:
        raise ValueError(f"n_folds must be between 2 and n_obs, got {n_folds}")
    if embargo < 0 or (embargo > 0 and scheme != "blocked_embargo"):
        raise ValueError("embargo must be 0 unless scheme is 'blocked_embargo'")

    if scheme == "random" and seed is None:
        raise ValueError("random folds need a seed, so reruns are identical")

    rows = np.arange(n_obs)
    if scheme == "random":
        rows = np.random.default_rng(seed).permutation(n_obs)
    validation_sets = [np.sort(block) for block in np.array_split(rows, n_folds)]

    folds = []
    for validation in validation_sets:
        if scheme == "blocked_embargo":
            too_close = (rows[:, None] >= validation.min() - embargo) & (
                rows[:, None] <= validation.max() + embargo
            )
            train = rows[~too_close.ravel()]
        else:
            train = np.setdiff1d(rows, validation)
        if len(train) == 0:
            raise ValueError(
                "a fold has no training rows: the embargo is too large for n_obs"
            )
        folds.append((train, validation))
    return folds


def interpolate_path(path_lambdas, coefs, intercepts, targets):
    """Coefficients and intercepts at ``targets``, interpolated along a fitted path.

    glmnet's ``lambda.interp``: linear in lambda between the two neighbouring points
    of the path, and the end point itself above the first lambda and below the last.
    ``path_lambdas`` must be descending; ``coefs`` is (n_path, p).

    >>> lam = np.array([2.0, 1.0])
    >>> c, b = interpolate_path(lam, np.array([[0.0], [4.0]]), np.array([1.0, 3.0]),
    ...                         np.array([3.0, 1.5, 0.5]))
    >>> c.ravel().tolist(), b.tolist()
    ([0.0, 2.0, 4.0], [1.0, 2.0, 3.0])
    """
    path_lambdas = np.asarray(path_lambdas, dtype=float)
    targets = np.clip(np.asarray(targets, dtype=float), path_lambdas[-1], path_lambdas[0])
    if len(path_lambdas) == 1:
        return np.repeat(coefs, len(targets), axis=0), np.repeat(intercepts, len(targets))
    ascending = path_lambdas[::-1]
    right = np.clip(np.searchsorted(ascending, targets, side="left"), 1, len(ascending) - 1)
    low, high = ascending[right - 1], ascending[right]  # target lies in [low, high]
    weight_high = ((targets - low) / (high - low))[:, None]
    i_high, i_low = len(path_lambdas) - 1 - right, len(path_lambdas) - right
    return (
        weight_high * coefs[i_high] + (1 - weight_high) * coefs[i_low],
        weight_high[:, 0] * intercepts[i_high] + (1 - weight_high[:, 0]) * intercepts[i_low],
    )


def _fold_fit(X, y, method, lambdas, default_path, lambda_min_ratio):
    """Coefficients and intercepts of one fold's training fit at ``lambdas``.

    With user-supplied lambdas, an exact fit at each of them, as glmnet does. On the
    default path, glmnet gives every fold its own path, built from the fold's training
    rows, with the null model at Ridge's first lambda, and then reads the fold's
    solutions at the full-sample lambdas by interpolation (``interpolate_path``).
    """
    if not default_path:
        fit = fit_path(X, y, method, lambdas)
        return fit.coefs, fit.intercepts
    fold_lambdas = lambda_path(X, y, method, lambda_min_ratio=lambda_min_ratio)
    fit = fit_path(X, y, method, fold_lambdas)
    coefs, intercepts = fit.coefs.copy(), fit.intercepts.copy()
    if method == "ridge":
        coefs[0], intercepts[0] = 0.0, y.mean()
    return interpolate_path(fold_lambdas, coefs, intercepts, lambdas)


def _cv_mean_squared_error(X, y, method, lambdas, fold_list, default_path, lambda_min_ratio):
    """Pooled validation MSE at each lambda (weights folds by their size)."""
    squared_error = np.zeros(len(lambdas))
    n_validated = 0
    for train, validation in fold_list:
        coefs, intercepts = _fold_fit(
            X[train], y[train], method, lambdas, default_path, lambda_min_ratio
        )
        predictions = intercepts[:, None] + coefs @ X[validation].T
        squared_error += ((y[validation][None, :] - predictions) ** 2).sum(axis=1)
        n_validated += len(validation)
    return squared_error / n_validated


def fit_cv(
    X,
    y,
    method,
    folds="random",
    n_folds=N_FOLDS,
    seed=None,
    embargo=0,
    lambdas=None,
    lambda_min_ratio=None,
):
    """Choose lambda by cross-validation, then refit on all the data.

    ``folds`` is a scheme name for ``make_folds`` or a ready-made list of
    (train_idx, validation_idx), so Ridge and Lasso can share one partition.
    The lambdas searched are the full-sample path. On the default path each fold
    builds its own path from its training rows and is read at those lambdas by
    interpolation, as ``cv.glmnet`` does (``_fold_fit``); with ``lambdas`` given, each
    fold is fitted exactly at them. Each fold standardizes with its own training rows.
    Ties in CV error go to the largest lambda. On the default path, a Ridge fit
    that picks the first lambda returns the intercept-only model, as glmnet does.
    """
    _check_method(method)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    default_path = lambdas is None
    if default_path:
        lambdas = lambda_path(X, y, method, lambda_min_ratio=lambda_min_ratio)
    lambdas = np.sort(np.asarray(lambdas, dtype=float))[::-1]

    if isinstance(folds, str):
        fold_list = make_folds(len(y), folds, n_folds, seed, embargo)
    else:
        fold_list = list(folds)

    cv_mean = _cv_mean_squared_error(
        X, y, method, lambdas, fold_list, default_path, lambda_min_ratio
    )
    best = int(np.argmin(cv_mean))  # first minimum = largest lambda on a tie
    if best == 0 and method == "ridge" and default_path:
        # glmnet's first Ridge solution is the intercept-only model, not the exact
        # Ridge solution at lambda_1 (which has tiny nonzero coefficients).
        coef, intercept, n_nonzero = np.zeros(X.shape[1]), float(y.mean()), 0
    else:
        final = fit_path(X, y, method, [lambdas[best]])
        coef = final.coefs[0]
        intercept = float(final.intercepts[0])
        n_nonzero = int(final.n_nonzero[0])
    return CVFit(
        coef=coef,
        intercept=intercept,
        lambda_hat=float(lambdas[best]),
        lambdas=lambdas,
        cv_mean=cv_mean,
        n_nonzero=n_nonzero,
        selected_first_lambda=best == 0,
    )
