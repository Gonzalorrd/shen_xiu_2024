"""Interim stand-ins for the shared modules the extension calls (team plan, Section 3).

The team plan assigns three shared modules to other workstreams:

- ``penalized.fit_cv(X, y, method, folds, seed)`` (Emilio): glmnet-style Ridge and
  Lasso tuned by cross-validation;
- ``expanding_window.run(panel, model, start, purge)`` (Alexander): one row per
  forecast origin with y, y_hat, the benchmark, lambda_hat and the number selected;
- ``inference.*(e1, e2, lags)`` (Emilio): forecast-comparison tests that return a
  statistic and a p-value.

None has landed yet. To avoid blocking the extension, this module implements the
same contracts with the smallest code that is faithful to the paper's setup. When
the shared modules land, ``run_extension.py`` switches its imports to them and
this file is deleted; the extension's tests then run against the shared code.

glmnet conventions reproduced (Appendix A.7; R's ``glmnet`` defaults)
------------------------------------------------------------------------
- Predictors standardized with the training sample's mean and population standard
  deviation; the intercept is unpenalized (y is centered).
- Lasso minimizes ``(1/2n)||y - Xb||^2 + lambda * ||b||_1``.
- Ridge minimizes ``(1/2n)||y - Xb||^2 + (lambda / s_y) * ||b||^2 / 2``, where s_y is
  the 1/n standard deviation of the fitting sample's y. glmnet standardizes y
  internally and reports lambda on the original scale. That leaves the Lasso
  objective unchanged but divides Ridge's effective penalty by s_y. Checked
  against glmnet 4.1.8: with s_y = 0.05, Ridge coefficients are 65% off without
  the 1/s_y and within 0.3% with it. Our returns have s_y of about 0.04 (monthly)
  to 0.16 (annual).
- A 100-point log-spaced lambda path from ``lambda_max`` down to
  ``lambda_min_ratio * lambda_max``, where the ratio is 1e-4 if n > p and 1e-2
  otherwise. ``lambda_max`` is the smallest lambda that zeroes every Lasso
  coefficient; for Ridge, glmnet uses the Lasso value divided by 1e-3.
- Random fold assignment, the path computed once on the full sample, and the
  lambda that minimizes the cross-validated mean squared error (``lambda.min``).
  Ties go to the largest lambda.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import lasso_path

N_LAMBDA = 100
N_FOLDS = 10
RIDGE_ALPHA_FLOOR = 1e-3  # glmnet computes Ridge's lambda_max as if alpha = 1e-3
# A coefficient counts as non-zero only above this fraction of sd(y), on the
# standardized scale. At lambda_max the Lasso solution is zero only up to rounding
# (about 1e-17, depending on the library versions), so an exact != 0 count would
# differ across machines. Same rule as penalized.NONZERO_TOL (#15).
NONZERO_TOL = 1e-10


@dataclass
class FitResult:
    """A fitted linear forecast on the original (unstandardized) scale."""

    coef: np.ndarray
    intercept: float
    lambda_: float
    lambda_path: np.ndarray
    n_nonzero: int

    def predict(self, X):
        """Forecast y from predictors X (rows are observations)."""
        return self.intercept + np.asarray(X, dtype=float) @ self.coef


def _standardize(X):
    """Center and scale columns by the population s.d.; constant columns get scale 1."""
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    return (X - mean) / scale, mean, scale


def glmnet_lambda_path(X, y, method, n_lambda=N_LAMBDA):
    """The glmnet default lambda path for standardized X and centered y.

    >>> X = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    >>> path = glmnet_lambda_path(X, np.array([1.0, 0.0, -1.0, 0.0]), "lasso")
    >>> float(path[0]), len(path)
    (0.5, 100)
    """
    n, p = X.shape
    lambda_max = np.max(np.abs(X.T @ y)) / n
    if method == "ridge":
        lambda_max /= RIDGE_ALPHA_FLOOR
    if lambda_max == 0:  # y is constant: any lambda gives the zero fit
        lambda_max = 1.0
    ratio = 1e-4 if n > p else 1e-2
    return np.geomspace(lambda_max, lambda_max * ratio, n_lambda)


def _coef_path(Xs, yc, method, lambdas):
    """Coefficients on standardized X for every lambda: array of shape (p, n_lambda)."""
    n = Xs.shape[0]
    if method == "ridge":
        # glmnet's effective Ridge penalty is lambda / s_y (module docstring), so
        # b(l) = (X'X/n + (l / s_y) I)^{-1} X'y/n, for every l at once through the SVD of X.
        y_scale = np.sqrt(np.mean(yc**2))
        if y_scale == 0:  # constant y: every fit is the zero fit
            return np.zeros((Xs.shape[1], len(lambdas)))
        U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
        Uty = U.T @ yc
        shrink = s[:, None] / (s[:, None] ** 2 + n * lambdas[None, :] / y_scale)
        return Vt.T @ (shrink * Uty[:, None])
    if method == "lasso":
        _, coefs, _ = lasso_path(Xs, yc, alphas=lambdas, max_iter=100_000, tol=1e-8)
        return coefs
    raise ValueError(f"method must be 'ridge' or 'lasso', got {method!r}")


def _fit_path(X, y, method, lambdas):
    """Fit the whole path on (X, y); return original-scale coefs (p, L) and intercepts (L,)."""
    Xs, x_mean, x_scale = _standardize(X)
    y_mean = y.mean()
    coefs = _coef_path(Xs, y - y_mean, method, lambdas) / x_scale[:, None]
    intercepts = y_mean - x_mean @ coefs
    return coefs, intercepts


def random_folds(n, n_folds=N_FOLDS, rng=None):
    """glmnet's default fold ids: ``sample(rep(1:nfolds, length = n))``, zero-based."""
    rng = np.random.default_rng(rng)
    n_folds = min(n_folds, n)
    return rng.permutation(np.resize(np.arange(n_folds), n))


def count_nonzero(coef, x_scale, y):
    """Number of coefficients above rounding noise: |coef * x_scale| > NONZERO_TOL * sd(y).

    >>> count_nonzero(np.array([1e-17, 0.0, 0.3]), np.ones(3), np.array([0.0, 2.0]))
    1
    """
    return int(np.sum(np.abs(coef * x_scale) > NONZERO_TOL * np.std(y)))


def fit_cv(X, y, method, folds=None, seed=None):
    """Fit Ridge or Lasso with lambda chosen by K-fold cross-validation (lambda.min).

    Parameters
    ----------
    X, y : array-like
        Training predictors (n x p) and target (n,).
    method : {"ridge", "lasso"}
    folds : array of int, optional
        Fold id of each row. Defaults to glmnet's random 10-fold assignment drawn
        from ``seed``. Pass the same folds to Ridge and Lasso for a paired comparison.
    seed : int or numpy Generator, optional
        Seeds the random folds when ``folds`` is not given.

    Returns
    -------
    FitResult
        Coefficients and intercept on the original scale, the chosen lambda, the
        path, and the number of non-zero coefficients.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    Xs, _, x_scale = _standardize(X)
    lambdas = glmnet_lambda_path(Xs, y - y.mean(), method)
    if folds is None:
        folds = random_folds(len(y), rng=seed)
    folds = np.asarray(folds)

    sq_err = np.zeros(len(lambdas))
    for k in np.unique(folds):
        train, test = folds != k, folds == k
        coefs, intercepts = _fit_path(X[train], y[train], method, lambdas)
        pred = intercepts[None, :] + X[test] @ coefs
        sq_err += ((y[test][:, None] - pred) ** 2).sum(axis=0)
    best = int(np.argmin(sq_err))  # first minimum = largest lambda among ties

    coefs, intercepts = _fit_path(X, y, method, lambdas[[best]])
    coef = coefs[:, 0]
    return FitResult(
        coef=coef,
        intercept=float(intercepts[0]),
        lambda_=float(lambdas[best]),
        lambda_path=lambdas,
        n_nonzero=count_nonzero(coef, x_scale, y),
    )


def fit_ols(X, y):
    """OLS with an intercept; the minimum-norm solution when X'X is singular."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    x_mean, y_mean = X.mean(axis=0), y.mean()
    coef = np.linalg.lstsq(X - x_mean, y - y_mean, rcond=None)[0]
    return FitResult(coef, float(y_mean - x_mean @ coef), np.nan, np.array([]), X.shape[1])


def run_expanding_window(X_lagged, y, first_train, first_forecast, last_forecast, fit_models):
    """One-step-ahead expanding-window forecasts, one row per forecast period.

    To forecast period t, every model is trained on the pairs (y_s, x_{s-1}) with
    ``first_train <= s < t`` and then applied to x_{t-1}. Each y_s in the window is
    realized by the end of period t-1, so no training target overlaps the forecast.

    Parameters
    ----------
    X_lagged : DataFrame
        Predictors already shifted one period (row t holds x_{t-1}).
    y : Series
        Target, indexed like ``X_lagged``.
    first_train, first_forecast, last_forecast : Timestamp-like
        First training period, and the first and last forecast periods (inclusive).
    fit_models : callable
        ``fit_models(X_train, y_train, origin_number)`` returns a dict
        ``{model_name: FitResult}``. ``origin_number`` (0, 1, ...) lets the caller
        seed each origin's CV folds.

    Returns
    -------
    DataFrame indexed by forecast date: ``y``, ``benchmark`` (prevailing mean),
    ``n_train``, and for each model ``yhat_<m>``, ``lambda_<m>``, ``nsel_<m>`` and
    ``floor_<m>`` (CV chose the smallest lambda on the path; False for OLS).
    """
    data = pd.concat([X_lagged, y.rename("__y__")], axis=1).dropna()
    data = data.loc[pd.Timestamp(first_train) :]
    targets = data.loc[pd.Timestamp(first_forecast) : pd.Timestamp(last_forecast)].index
    predictors = list(X_lagged.columns)

    rows = []
    for i, t in enumerate(targets):
        train = data.loc[data.index < t]
        X_tr, y_tr = train[predictors].to_numpy(), train["__y__"].to_numpy()
        x_t = data.loc[[t], predictors].to_numpy()
        row = {
            "date": t,
            "y": data.at[t, "__y__"],
            "benchmark": y_tr.mean(),
            "n_train": len(y_tr),
        }
        for name, fit in fit_models(X_tr, y_tr, i).items():
            row[f"yhat_{name}"] = float(fit.predict(x_t)[0])
            row[f"lambda_{name}"] = fit.lambda_
            row[f"nsel_{name}"] = fit.n_nonzero
            # CV chose the smallest lambda on the path: the grid floor bound the fit.
            row[f"floor_{name}"] = bool(
                len(fit.lambda_path) and np.isclose(fit.lambda_, fit.lambda_path[-1])
            )
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


def r2_oos(y, yhat, benchmark):
    """Out-of-sample R^2 against a benchmark forecast, in decimals (not percent)."""
    y, yhat, benchmark = (np.asarray(a, dtype=float) for a in (y, yhat, benchmark))
    return 1.0 - np.sum((y - yhat) ** 2) / np.sum((y - benchmark) ** 2)


def newey_west_variance(x, lags):
    """Long-run variance of a series with Bartlett weights (lags = 0 gives the sample variance).

    >>> float(newey_west_variance(np.array([1.0, -1.0, 1.0, -1.0]), 0))
    1.0
    """
    u = np.asarray(x, dtype=float)
    u = u - u.mean()
    T = len(u)
    var = u @ u / T
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / T
    return var


def diebold_mariano(e1, e2, h=1, lags=None):
    """Diebold-Mariano test of equal squared-error loss, with the HLN correction.

    The loss differential is ``d = e1^2 - e2^2``, so a positive statistic means
    model 2 is more accurate. Harvey, Leybourne and Newbold (1997) scale the
    statistic by ``sqrt((T + 1 - 2h + h(h-1)/T) / T)`` and compare it with a
    t distribution with T-1 degrees of freedom. ``lags`` defaults to h-1.

    Returns
    -------
    (statistic, p_value_two_sided, p_value_model2_better)
    """
    d = np.asarray(e1, dtype=float) ** 2 - np.asarray(e2, dtype=float) ** 2
    T = len(d)
    lags = h - 1 if lags is None else lags
    dm = d.mean() / np.sqrt(newey_west_variance(d, lags) / T)
    stat = dm * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    dist = stats.t(df=T - 1)
    return float(stat), float(2 * dist.sf(abs(stat))), float(dist.sf(stat))


def clark_west(y, yhat_model, yhat_benchmark, lags=0):
    """Clark-West (2007) test that a model nesting the benchmark forecasts better.

    ``f_t = (y - yhat_bench)^2 - [(y - yhat_model)^2 - (yhat_bench - yhat_model)^2]``;
    the statistic is the t-ratio of mean(f) with a Newey-West variance, compared
    one-sided with the standard normal.

    Returns
    -------
    (statistic, p_value_model_better)
    """
    y, ym, yb = (np.asarray(a, dtype=float) for a in (y, yhat_model, yhat_benchmark))
    f = (y - yb) ** 2 - ((y - ym) ** 2 - (yb - ym) ** 2)
    stat = f.mean() / np.sqrt(newey_west_variance(f, lags) / len(f))
    return float(stat), float(stats.norm.sf(stat))


def moving_block_bootstrap_indices(T, block, n_boot, rng=None):
    """Index arrays (n_boot x T) for a moving-block bootstrap with the given block length."""
    rng = np.random.default_rng(rng)
    n_blocks = int(np.ceil(T / block))
    starts = rng.integers(0, T - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)
    return idx[:, :T]
