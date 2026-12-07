"""Tests for penalized.py: each one checks a property that does not depend on the
code under test (a closed form, scikit-learn, or the optimality conditions)."""

import json
from pathlib import Path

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
    reports lambda on the original scale (see _ridge_path_standardized). Compare
    predictions on the same data."""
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


def test_rounding_residue_is_not_counted_as_a_nonzero_coefficient(data, monkeypatch):
    """Some library versions leave ~1e-17 in a coefficient that is zero in theory
    (a predictor sitting exactly on the Lasso threshold at lambda_max). That must not
    count as non-zero, or n_nonzero would depend on the numpy/scikit-learn version."""
    X, y = data

    def solver_with_residue(X_std, y_centered, lambdas):
        coefs = np.zeros((len(lambdas), X_std.shape[1]))
        coefs[:, 0] = 3e-17  # rounding residue
        coefs[:, 1] = 0.5  # a real coefficient
        return coefs

    monkeypatch.setattr(penalized, "_lasso_path_standardized", solver_with_residue)
    fit = penalized.fit_path(X, y, "lasso", [1.0, 0.1])
    assert list(fit.n_nonzero) == [1, 1]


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


###########################
## Folds and cross-validation
###########################
SCHEMES_AND_EMBARGO = [("random", 0), ("blocked", 0), ("blocked_embargo", 3)]


@pytest.mark.parametrize("scheme, embargo", SCHEMES_AND_EMBARGO)
def test_folds_validate_every_row_exactly_once(scheme, embargo):
    folds = penalized.make_folds(103, scheme, n_folds=10, seed=1, embargo=embargo)
    validation_rows = np.concatenate([validation for _, validation in folds])
    assert sorted(validation_rows) == list(range(103))
    sizes = [len(validation) for _, validation in folds]
    assert max(sizes) - min(sizes) <= 1
    for train, validation in folds:
        assert np.intersect1d(train, validation).size == 0


def test_blocked_folds_are_contiguous_blocks_in_order():
    folds = penalized.make_folds(100, "blocked", n_folds=5)
    for k, (_, validation) in enumerate(folds):
        assert np.array_equal(validation, np.arange(20 * k, 20 * (k + 1)))


def test_embargo_drops_rows_next_to_validation_on_both_sides():
    embargo = 4
    folds = penalized.make_folds(100, "blocked_embargo", n_folds=5, embargo=embargo)
    for train, validation in folds:
        low, high = validation.min(), validation.max()
        expected = [i for i in range(100) if i < low - embargo or i > high + embargo]
        assert list(train) == expected


def test_random_folds_depend_on_the_seed():
    same_a = penalized.make_folds(50, "random", seed=7)
    same_b = penalized.make_folds(50, "random", seed=7)
    other = penalized.make_folds(50, "random", seed=8)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(same_a, same_b))
    assert not all(np.array_equal(a[1], b[1]) for a, b in zip(same_a, other))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scheme": "shuffled"},
        {"scheme": "random", "embargo": 2},
        {"scheme": "blocked_embargo", "embargo": -1},
        {"scheme": "random", "n_folds": 1},
        {"scheme": "random", "seed": None},
        {"scheme": "blocked_embargo", "n_folds": 2, "embargo": 60},
    ],
)
def test_make_folds_rejects_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        penalized.make_folds(50, **kwargs)


def test_cv_error_matches_a_hand_computed_validation_mse(data):
    """One fold, one tiny lambda: Ridge is OLS, so the CV error is the validation
    MSE of an OLS fit on the training rows, computed here with lstsq."""
    X, y = data
    train, validation = np.arange(150), np.arange(150, 200)
    result = penalized.fit_cv(
        X, y, "ridge", folds=[(train, validation)], lambdas=[1e-12]
    )
    design = np.column_stack([np.ones(len(train)), X[train]])
    ols = np.linalg.lstsq(design, y[train], rcond=None)[0]
    residuals = y[validation] - (ols[0] + X[validation] @ ols[1:])
    assert result.cv_mean[0] == pytest.approx(np.mean(residuals**2), rel=1e-6)


@pytest.mark.parametrize("method", ["ridge", "lasso"])
def test_fit_cv_picks_the_cv_minimizer_and_refits_on_all_data(data, method):
    X, y = data
    result = penalized.fit_cv(X, y, method, seed=0)
    best = int(np.argmin(result.cv_mean))
    assert result.lambda_hat == result.lambdas[best]
    assert np.all(np.diff(result.lambdas) < 0)
    refit = penalized.fit_path(X, y, method, [result.lambda_hat])
    assert np.allclose(result.coef, refit.coefs[0])
    assert result.intercept == pytest.approx(refit.intercepts[0])
    assert result.n_nonzero == refit.n_nonzero[0]
    assert result.selected_first_lambda == (best == 0)


def test_fit_cv_sorts_user_lambdas_from_largest_to_smallest(data):
    X, y = data
    result = penalized.fit_cv(X, y, "ridge", lambdas=[0.001, 1.0, 0.1], seed=0)
    assert list(result.lambdas) == [1.0, 0.1, 0.001]


def test_scheme_name_and_equivalent_fold_list_give_the_same_fit(data):
    X, y = data
    by_name = penalized.fit_cv(X, y, "lasso", folds="random", seed=3)
    fold_list = penalized.make_folds(len(y), "random", seed=3)
    by_list = penalized.fit_cv(X, y, "lasso", folds=fold_list)
    assert np.allclose(by_name.coef, by_list.coef)
    assert by_name.lambda_hat == by_list.lambda_hat


def test_same_seed_gives_identical_fit_and_new_seed_changes_folds(data):
    X, y = data
    first = penalized.fit_cv(X, y, "lasso", seed=5)
    second = penalized.fit_cv(X, y, "lasso", seed=5)
    other = penalized.fit_cv(X, y, "lasso", seed=6)
    assert np.array_equal(first.coef, second.coef)
    assert np.array_equal(first.cv_mean, second.cv_mean)
    assert not np.array_equal(first.cv_mean, other.cv_mean)


def test_strong_signal_is_recovered_and_does_not_pick_the_first_lambda():
    rng = np.random.default_rng(0)
    beta = np.arange(1, 11) / 5
    X = rng.normal(size=(300, 10))
    y = X @ beta + 0.1 * rng.normal(size=300)
    result = penalized.fit_cv(X, y, "lasso", seed=0)
    assert not result.selected_first_lambda
    assert np.allclose(result.coef, beta, atol=0.05)


def test_ridge_picking_the_first_lambda_returns_the_intercept_only_model():
    """As glmnet does: y unrelated to X makes CV pick lambda_1, and the fit is the
    null model, not the exact Ridge solution at lambda_1."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 15))
    y = rng.normal(size=120)
    result = penalized.fit_cv(X, y, "ridge", seed=0)
    assert result.selected_first_lambda
    assert np.all(result.coef == 0)
    assert result.n_nonzero == 0
    assert result.intercept == pytest.approx(y.mean())


def test_a_single_huge_lambda_is_the_first_lambda_and_gives_all_zeros(data):
    X, y = data
    huge = 10 * penalized.lambda_max(X, y, "lasso")
    result = penalized.fit_cv(X, y, "lasso", lambdas=[huge], seed=0)
    assert result.selected_first_lambda
    assert result.n_nonzero == 0
    assert result.intercept == pytest.approx(y.mean())


def test_lambda_path_rejects_a_constant_target(data):
    X, _ = data
    with pytest.raises(ValueError, match="lambda_max is 0"):
        penalized.lambda_path(X, np.ones(X.shape[0]), "lasso")


###########################
## cv.glmnet's fold procedure
###########################
def test_interpolation_is_linear_in_lambda_and_clamps_at_both_ends():
    lambdas = np.array([4.0, 2.0, 1.0])
    coefs = np.array([[0.0, 8.0], [2.0, 4.0], [6.0, 0.0]])
    intercepts = np.array([1.0, 2.0, 5.0])
    targets = np.array([9.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.1])
    got_coefs, got_intercepts = penalized.interpolate_path(lambdas, coefs, intercepts, targets)
    ascending = lambdas[::-1]
    for j in range(2):
        assert np.allclose(got_coefs[:, j], np.interp(targets, ascending, coefs[::-1, j]))
    assert np.allclose(got_intercepts, np.interp(targets, ascending, intercepts[::-1]))
    assert np.allclose(got_coefs[0], coefs[0]) and np.allclose(got_coefs[-1], coefs[-1])


@pytest.mark.parametrize("method", ["ridge", "lasso"])
def test_default_path_cv_error_is_read_from_the_folds_own_path(data, method):
    """One fold, default path: the CV error is the validation MSE of the fold's own
    path (its own lambda_max, the null model at Ridge's first lambda), read at the
    full-sample lambdas with numpy's interpolation. Fitting the fold exactly at the
    full-sample lambdas, as before, gives a different curve."""
    X, y = data
    train, validation = np.arange(150), np.arange(150, 200)
    result = penalized.fit_cv(X, y, method, folds=[(train, validation)])

    fold_lambdas = penalized.lambda_path(X[train], y[train], method)
    fit = penalized.fit_path(X[train], y[train], method, fold_lambdas)
    coefs, intercepts = fit.coefs.copy(), fit.intercepts.copy()
    if method == "ridge":
        coefs[0], intercepts[0] = 0.0, y[train].mean()
    clipped = np.clip(result.lambdas, fold_lambdas[-1], fold_lambdas[0])
    ascending = fold_lambdas[::-1]
    read_coefs = np.column_stack(
        [np.interp(clipped, ascending, coefs[::-1, j]) for j in range(X.shape[1])]
    )
    read_intercepts = np.interp(clipped, ascending, intercepts[::-1])
    residuals = y[validation][None, :] - (read_intercepts[:, None] + read_coefs @ X[validation].T)
    assert np.allclose(result.cv_mean, (residuals**2).mean(axis=1), rtol=1e-9)

    exact = penalized.fit_path(X[train], y[train], method, result.lambdas)
    exact_residuals = y[validation][None, :] - (
        exact.intercepts[:, None] + exact.coefs @ X[validation].T
    )
    assert not np.allclose(result.cv_mean, (exact_residuals**2).mean(axis=1), rtol=1e-6)


def test_the_folds_own_ridge_path_starts_at_the_null_model(data):
    """Above the fold's first lambda, Ridge is the null model: a huge first lambda in
    the full sample gives the validation rows' MSE around the training mean."""
    X, y = data
    train, validation = np.arange(150), np.arange(150, 200)
    fold_top = penalized.lambda_max(X[train], y[train], "ridge")
    coefs, intercepts = penalized._fold_fit(
        X[train], y[train], "ridge", np.array([10 * fold_top, fold_top]), True, None
    )
    assert np.all(coefs == 0)
    assert intercepts == pytest.approx(np.full(2, y[train].mean()))


def test_explicit_lambdas_are_fitted_exactly_in_every_fold(data):
    X, y = data
    train = np.arange(150)
    lambdas = np.array([0.5, 0.05, 0.005])
    coefs, intercepts = penalized._fold_fit(X[train], y[train], "ridge", lambdas, False, None)
    exact = penalized.fit_path(X[train], y[train], "ridge", lambdas)
    assert np.array_equal(coefs, exact.coefs) and np.array_equal(intercepts, exact.intercepts)


REFERENCE = json.loads((Path(__file__).parent / "cv_glmnet_reference.json").read_text())


@pytest.mark.parametrize("problem", ["n_gt_p", "n_lt_p"])
@pytest.mark.parametrize("method, rtol, n_compared", [("ridge", 1e-4, 100), ("lasso", 5e-4, 30)])
def test_cv_curve_matches_cv_glmnet(problem, method, rtol, n_compared):
    """Stored output of R's cv.glmnet (glmnet 4.1.8) on the same data and folds, made by
    make_cv_glmnet_reference.py. Ridge matches along the whole path. Lasso is compared on
    the first 30 lambdas: further down, glmnet stops its coordinate descent at a looser
    tolerance than ours, so its own solutions are less exact there."""
    ref = REFERENCE[problem]
    X, y, foldid = np.array(ref["X"]), np.array(ref["y"]), np.array(ref["foldid"])
    folds = [(np.where(foldid != k)[0], np.where(foldid == k)[0]) for k in np.unique(foldid)]
    result = penalized.fit_cv(X, y, method, folds=folds)
    k = min(n_compared, len(ref[method]["lambda"]))
    assert np.allclose(result.lambdas[:k], ref[method]["lambda"][:k], rtol=1e-10)
    assert np.allclose(result.cv_mean[:k], ref[method]["cvm"][:k], rtol=rtol)
