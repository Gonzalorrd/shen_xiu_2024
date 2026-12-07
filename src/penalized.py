"""Ridge and Lasso with glmnet conventions: standardization, lambda path, solvers.

Everyone on the team fits penalized regressions through this module so that all
results use the same conventions as R's glmnet, which the paper used.

Objective, for a penalty level ``lam`` (glmnet's ``lambda``), with the columns of
X standardized and an unpenalized intercept:

    (1 / 2n) * ||y - b0 - X b||^2  +  lam * penalty(b)

    ridge: penalty(b) = 0.5 * ||b||_2^2        lasso: penalty(b) = ||b||_1

Coefficients are returned on the ORIGINAL scale of X, so ``intercept + X @ coef``
predicts y for any new X.

This file covers the path and the fixed-lambda fits. Cross-validation
(``fit_cv`` and its fold schemes) lives in the next module section.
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

METHODS = ("ridge", "lasso")


@dataclass
class PathFit:
    """Fits along a lambda path.

    coefs:      (n_lambdas, p) coefficients on the original scale of X
    intercepts: (n_lambdas,) intercepts
    lambdas:    (n_lambdas,) penalty levels, largest first
    n_nonzero:  (n_lambdas,) number of non-zero coefficients at each lambda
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
    return PathFit(
        coefs=coefs,
        intercepts=intercepts,
        lambdas=lambdas,
        n_nonzero=(coefs != 0).sum(axis=1),
    )
