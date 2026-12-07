"""Tests for penalized.py: each one checks a property that does not depend on the
code under test (a closed form, scikit-learn, or the optimality conditions)."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge

import penalized


@pytest.fixture(scope="module")
def data():
    """A small regression problem with correlated columns of different scales."""
    rng = np.random.default_rng(0)
    n_obs, n_features = 200, 20
    mixing = rng.normal(size=(n_features, n_features)) / np.sqrt(n_features)
    X = rng.normal(size=(n_obs, n_features)) @ mixing
    X = X * rng.uniform(0.5, 5.0, size=n_features) + rng.normal(size=n_features)
    beta = np.zeros(n_features)
    beta[:5] = [2.0, -1.0, 0.5, 1.5, -0.7]
    y = 3.0 + X @ beta + rng.normal(size=n_obs)
    return X, y


def test_standardize_columns_gives_mean_zero_and_unit_mean_square(data):
    X, _ = data
    X_std, means, scales = penalized.standardize_columns(X)
    assert np.allclose(X_std.mean(axis=0), 0.0)
    assert np.allclose((X_std**2).mean(axis=0), 1.0)
    assert np.allclose(X_std * scales + means, X)


def test_constant_column_is_rejected(data):
    X, _ = data
    X_bad = X.copy()
    X_bad[:, 3] = 7.0
    with pytest.raises(ValueError, match="constant column"):
        penalized.standardize_columns(X_bad)


def test_unknown_method_is_rejected(data):
    X, y = data
    with pytest.raises(ValueError, match="method must be one of"):
        penalized.fit_path(X, y, "elastic", [0.1])


@pytest.mark.parametrize("method", ["ridge", "lasso"])
def test_predictions_do_not_depend_on_the_scale_of_a_column(data, method):
    """Standardization makes the fit invariant to rescaling a predictor."""
    X, y = data
    X_rescaled = X.copy()
    X_rescaled[:, 2] *= 1000.0
    lam = 0.1
    base = penalized.fit_path(X, y, method, [lam])
    rescaled = penalized.fit_path(X_rescaled, y, method, [lam])
    pred_base = base.intercepts[0] + X @ base.coefs[0]
    pred_rescaled = rescaled.intercepts[0] + X_rescaled @ rescaled.coefs[0]
    assert np.allclose(pred_base, pred_rescaled, atol=1e-6)


def test_ridge_matches_scikit_learn_at_fixed_lambda(data):
    """Our objective has 1/2n in front, scikit-learn's Ridge has no 1/n, so
    scikit-learn's alpha equals n * lam / sd(y), because glmnet standardizes y and
    reports lambda on the original scale (see _ridge_path_standardized). Compare predictions on the same data."""
    X, y = data
    n_obs = X.shape[0]
    lam = 0.05
    ours = penalized.fit_path(X, y, "ridge", [lam])
    X_std, means, scales = penalized.standardize_columns(X)
    reference = Ridge(alpha=n_obs * lam / y.std()).fit(X_std, y)
    ours_pred = ours.intercepts[0] + X @ ours.coefs[0]
    assert np.allclose(ours_pred, reference.predict(X_std), atol=1e-8)


def test_ridge_lambda_is_relative_to_the_scale_of_y(data):
    """glmnet's penalty is lam / sd(y), so multiplying y by c and lam by c gives
    the same fit times c. A penalty that ignored sd(y) would shrink the small-y
    fit far more and fail this."""
    X, y = data
    scale = 0.05
    lambdas = np.array([0.05, 0.5])
    base = penalized.fit_path(X, y, "ridge", lambdas)
    small = penalized.fit_path(X, scale * y, "ridge", scale * lambdas)
    assert np.allclose(small.coefs, scale * base.coefs, rtol=1e-8)
    assert np.allclose(small.intercepts, scale * base.intercepts, rtol=1e-8)


@pytest.mark.parametrize("method", ["ridge", "lasso"])
def test_fit_path_returns_rows_in_the_order_of_the_lambdas_given(data, method):
    """An ascending input must give the same coefficients per lambda as a descending
    one, with each row labelled by its own lambda."""
    X, y = data
    descending = penalized.fit_path(X, y, method, [0.5, 0.1, 0.02])
    ascending = penalized.fit_path(X, y, method, [0.02, 0.1, 0.5])
    assert np.array_equal(ascending.lambdas, [0.02, 0.1, 0.5])
    assert np.allclose(ascending.coefs, descending.coefs[::-1], atol=1e-8)
    assert np.allclose(ascending.intercepts, descending.intercepts[::-1], atol=1e-8)


def test_ridge_with_tiny_lambda_equals_ols(data):
    """As lam -> 0 and n > p, Ridge is ordinary least squares."""
    X, y = data
    ours = penalized.fit_path(X, y, "ridge", [1e-12])
    design = np.column_stack([np.ones(len(y)), X])
    ols = np.linalg.lstsq(design, y, rcond=None)[0]
    assert np.allclose(ours.intercepts[0], ols[0], atol=1e-6)
    assert np.allclose(ours.coefs[0], ols[1:], atol=1e-6)


@pytest.mark.parametrize("lam", [0.02, 0.1, 0.5])
def test_lasso_satisfies_the_optimality_conditions(data, lam):
    """KKT conditions on standardized data, with g_j = x_j' r / n:
    active coefficients have g_j = lam * sign(b_j); inactive ones |g_j| <= lam."""
    X, y = data
    fit = penalized.fit_path(X, y, "lasso", [lam])
    X_std, means, scales = penalized.standardize_columns(X)
    residual = y - fit.intercepts[0] - X @ fit.coefs[0]
    gradient = X_std.T @ residual / len(y)
    coef_std = fit.coefs[0] * scales
    active = coef_std != 0
    assert active.any() and not active.all(), "pick lam so some, not all, are active"
    assert np.allclose(gradient[active], lam * np.sign(coef_std[active]), atol=1e-6)
    assert np.all(np.abs(gradient[~active]) <= lam + 1e-6)


def test_lasso_lambda_max_is_the_threshold_for_all_zeros(data):
    """At lambda_max every coefficient is 0; just below it, some are not."""
    X, y = data
    top = penalized.lambda_max(X, y, "lasso")
    at_top = penalized.fit_path(X, y, "lasso", [top])
    just_below = penalized.fit_path(X, y, "lasso", [0.99 * top])
    assert at_top.n_nonzero[0] == 0
    assert just_below.n_nonzero[0] >= 1


def test_ridge_first_lambda_is_small_but_not_exactly_zero(data):
    """glmnet's Ridge path starts near zero but never at exactly zero. This is why
    #Zero in the Monte Carlo is defined as 'CV picked the first lambda'."""
    X, y = data
    path = penalized.lambda_path(X, y, "ridge")
    first = penalized.fit_path(X, y, "ridge", path[:1])
    _, _, scales = penalized.standardize_columns(X)
    largest_std_coef = np.max(np.abs(first.coefs[0] * scales))
    assert 0 < largest_std_coef < 1e-2


@pytest.mark.parametrize("method", ["ridge", "lasso"])
def test_lambda_path_is_100_log_spaced_values_from_lambda_max(data, method):
    X, y = data
    path = penalized.lambda_path(X, y, method)
    assert len(path) == 100
    assert np.all(np.diff(path) < 0)
    assert path[0] == pytest.approx(penalized.lambda_max(X, y, method))
    assert path[-1] / path[0] == pytest.approx(1e-4)
    assert np.allclose(np.diff(np.log(path)), np.diff(np.log(path))[0])


def test_default_min_ratio_follows_glmnet_rule():
    assert penalized.default_lambda_min_ratio(500, 300) == 1e-4
    assert penalized.default_lambda_min_ratio(100, 300) == 1e-2
    assert penalized.default_lambda_min_ratio(100, 100) == 1e-4  # n == p: not "n < p"
