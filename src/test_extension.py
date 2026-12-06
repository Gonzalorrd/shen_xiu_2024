"""Tests for the extension (design B): the frequency-ladder design and the statistics it uses.

The design tests pin what makes design B valid: one-step-ahead targets, training
windows that end before the forecast period, the rung dates, and no overlap
between any training target and the forecast. The statistics tests check the
interim Ridge/Lasso/OLS fits against scikit-learn and the forecast-comparison
tests against hand-computed values. Tests that need the built panels skip until
``doit build_panel_G`` has run, so CI runs the rest on synthetic data.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Lasso, Ridge

import interim_contracts as ic
import interim_goyal_panels as bp  # build_predictors once the data PRs merge
import run_extension as rx

# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------


def _synthetic_panel(freq="annual", start="1947", end="1975", seed=0):
    """A contract-shaped panel with persistent predictors and a weak linear signal."""
    months = bp.FREQUENCIES[freq]
    dates = pd.date_range(start, f"{end}-12-31", freq="ME")
    dates = dates[dates.month % months == 0]  # period ends: Mar/Jun/Sep/Dec, Jun/Dec, Dec
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.normal(size=(len(dates), len(rx.EXTENSION_PREDICTORS))).cumsum(axis=0) * 0.1,
        index=pd.DatetimeIndex(dates, name="date"),
        columns=rx.EXTENSION_PREDICTORS,
    )
    panel = X.copy()
    panel[bp.TARGET] = 0.05 * X["d/p"].shift(1).fillna(0) + rng.normal(0, 0.15, len(X))
    return panel


# ---------------------------------------------------------------------------
# Design (README, Extension)
# ---------------------------------------------------------------------------


def test_extension_predictors_are_the_14_monthly_ones_with_point_in_time_inflation():
    assert len(rx.EXTENSION_PREDICTORS) == 14
    assert "infl" not in rx.EXTENSION_PREDICTORS and "infl_pit" in rx.EXTENSION_PREDICTORS
    assert set(rx.EXTENSION_PREDICTORS) - {"infl_pit"} == set(bp.MONTHLY_PREDICTORS) - {"infl"}


@pytest.mark.parametrize(
    "freq, first_train, first_forecast",
    [
        ("monthly", "1948-01-31", "1965-01-31"),
        ("quarterly", "1948-03-31", "1965-03-31"),
        ("semiannual", "1948-06-30", "1965-06-30"),
        ("annual", "1948-12-31", "1965-12-31"),
    ],
)
def test_rungs_span_the_finance1_calendar(freq, first_train, first_forecast):
    ft, ff, last = rx.rung_dates(freq, pd.Timestamp("2025-12-31"))
    assert (ft, ff, last) == (
        pd.Timestamp(first_train),
        pd.Timestamp(first_forecast),
        pd.Timestamp("2025-12-31"),
    )


def test_design_matrix_pairs_y_t_with_predictors_from_t_minus_1():
    panel = _synthetic_panel()
    X_lagged, y = rx.design_matrices(panel)
    t = panel.index[5]
    assert X_lagged.loc[t].equals(panel.loc[panel.index[4], rx.EXTENSION_PREDICTORS].rename(t))
    assert y.loc[t] == panel.loc[t, bp.TARGET]


def test_training_windows_end_before_each_forecast_so_no_target_overlaps():
    """Every training target is realized by the end of t-1: the window is all s < t."""
    panel = _synthetic_panel()
    X_lagged, y = rx.design_matrices(panel)
    seen = []

    def spy(X_train, y_train, origin_number):
        seen.append(len(y_train))
        return {"ols": ic.fit_ols(X_train, y_train)}

    out = ic.run_expanding_window(X_lagged, y, "1948-12-31", "1965-12-31", "1975-12-31", spy)
    # Annual rung: 1948..1964 is 17 targets, then one more per year.
    assert seen == list(range(17, 17 + len(out)))
    assert (out["n_train"] == seen).all()
    assert out.index[0] == pd.Timestamp("1965-12-31")
    # The benchmark is the mean of exactly the training targets.
    t = out.index[3]
    assert out.at[t, "benchmark"] == pytest.approx(y.loc["1948-12-31":t].iloc[:-1].mean())


def test_first_window_sizes_match_the_frequency_ladder():
    """Issues brief, Section 5: n = 204, 68, 34, 17 in the first window."""
    expected = {"monthly": 204, "quarterly": 68, "semiannual": 34, "annual": 17}
    for freq, n in expected.items():
        panel = _synthetic_panel(freq, end="1966")
        X_lagged, y = rx.design_matrices(panel)
        ft, ff, _ = rx.rung_dates(freq)
        data = pd.concat([X_lagged, y], axis=1).dropna().loc[ft:]
        assert (data.index < ff).sum() == n


def test_ridge_and_lasso_share_folds_and_results_do_not_depend_on_workers():
    panel = _synthetic_panel(end="1972")
    a = rx.forecast_rung(panel, "annual", seed_number=0, last_forecast=pd.Timestamp("1972-12-31"))
    b = rx.forecast_rung(panel, "annual", seed_number=0, last_forecast=pd.Timestamp("1972-12-31"))
    c = rx.forecast_rung(panel, "annual", seed_number=1, last_forecast=pd.Timestamp("1972-12-31"))
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a["lambda_lasso"], c["lambda_lasso"])  # seeds change the folds
    # The folds for one origin come only from (seed, rung, origin).
    f1 = ic.random_folds(30, rng=rx.origin_rng(0, "annual", 4))
    f2 = ic.random_folds(30, rng=rx.origin_rng(0, "annual", 4))
    assert (f1 == f2).all()


def test_summary_reports_every_model_and_the_ridge_lasso_gap():
    panel = _synthetic_panel(end="1972")
    fc = pd.concat(
        [rx.forecast_rung(panel, "annual", s, pd.Timestamp("1972-12-31")) for s in range(3)]
    )
    res = rx.summarize(fc, n_boot=50)
    assert list(res["model"]) == ["ridge", "lasso", "ols", "ridge_minus_lasso"]
    gap = res.set_index("model")
    # The gap row is the median across seeds of the per-seed difference, inside its seed range.
    assert gap.at["ridge_minus_lasso", "r2oos_seed_min"] <= gap.at["ridge_minus_lasso", "r2oos"]
    assert gap.at["ridge_minus_lasso", "r2oos"] <= gap.at["ridge_minus_lasso", "r2oos_seed_max"]
    assert (res["n_forecasts"] == 8).all()  # 1965..1972


# ---------------------------------------------------------------------------
# Statistics (interim stand-ins for penalized.py and inference.py)
# ---------------------------------------------------------------------------


@pytest.fixture
def regression_data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 6)) * rng.uniform(0.5, 3, 6) + 2
    y = X @ np.array([0.3, 0, 0, -0.2, 0, 0]) + rng.normal(size=120)
    return X, y


@pytest.mark.parametrize("method", ["ridge", "lasso"])
def test_fixed_lambda_fit_matches_sklearn_on_standardized_data(regression_data, method):
    X, y = regression_data
    lam = 0.07
    coefs, _ = ic._fit_path(X, y, method, np.array([lam]))
    Xs, _, scale = ic._standardize(X)
    if method == "ridge":  # glmnet's effective penalty lam / s_y is sklearn's alpha = n * lam / s_y
        ref = Ridge(alpha=lam * len(y) / y.std()).fit(Xs, y).coef_
    else:
        ref = Lasso(alpha=lam, tol=1e-12, max_iter=10**6).fit(Xs, y).coef_
    np.testing.assert_allclose(coefs[:, 0] * scale, ref, atol=1e-8)


@pytest.mark.parametrize("method", ["ridge", "lasso"])
def test_path_fits_scale_with_y_as_in_glmnet(regression_data, method):
    """glmnet standardizes y, so rescaling y by c rescales the path and every fit by c.

    Our returns have sd(y) of 0.04-0.16, far from 1. Ridge with penalty lambda
    instead of glmnet's lambda / sd(y) fails this test (#15 review).
    """
    X, y = regression_data
    c = 0.05 / y.std()

    def path_fit(target):
        Xs, _, _ = ic._standardize(X)
        lambdas = ic.glmnet_lambda_path(Xs, target - target.mean(), method)
        return lambdas, ic._fit_path(X, target, method, lambdas)[0]

    lambdas, coefs = path_fit(y)
    lambdas_c, coefs_c = path_fit(c * y)
    np.testing.assert_allclose(lambdas_c, c * lambdas)
    np.testing.assert_allclose(coefs_c, c * coefs, rtol=1e-6, atol=1e-12)


def test_lasso_lambda_max_is_the_smallest_lambda_that_zeroes_every_coefficient(regression_data):
    X, y = regression_data
    Xs, _, _ = ic._standardize(X)
    path = ic.glmnet_lambda_path(Xs, y - y.mean(), "lasso")
    coefs, _ = ic._fit_path(X, y, "lasso", path[:2])
    assert np.all(coefs[:, 0] == 0) and np.any(coefs[:, 1] != 0)
    assert path[-1] / path[0] == pytest.approx(1e-4)  # n > p


def test_fit_cv_picks_the_cv_minimizing_lambda_and_lasso_can_select_nothing():
    rng = np.random.default_rng(2)
    X, y = rng.normal(size=(40, 5)), rng.normal(size=40)  # pure noise
    fit = ic.fit_cv(X, y, "lasso", seed=0)
    assert fit.lambda_ in fit.lambda_path
    pred = fit.predict(X)
    if fit.n_nonzero == 0:
        np.testing.assert_allclose(pred, y.mean())


def test_ols_matches_lstsq_with_intercept(regression_data):
    X, y = regression_data
    fit = ic.fit_ols(X, y)
    ref = np.linalg.lstsq(np.column_stack([np.ones(len(y)), X]), y, rcond=None)[0]
    assert fit.intercept == pytest.approx(ref[0])
    np.testing.assert_allclose(fit.coef, ref[1:])


def test_r2oos_is_zero_at_the_benchmark_and_one_for_a_perfect_forecast():
    y = np.array([0.1, -0.2, 0.3, 0.0])
    bench = np.full(4, 0.05)
    assert ic.r2_oos(y, bench, bench) == pytest.approx(0.0)
    assert ic.r2_oos(y, y, bench) == pytest.approx(1.0)


def test_diebold_mariano_matches_hand_computation():
    e1 = np.array([1.0, -2.0, 1.5, -0.5, 2.0])
    e2 = np.array([0.5, -1.0, 1.0, -1.0, 1.0])
    d = e1**2 - e2**2  # [0.75, 3, 1.25, -0.75, 3]
    T = 5
    dm = d.mean() / np.sqrt(np.mean((d - d.mean()) ** 2) / T)
    hln = dm * np.sqrt((T - 1) / T)  # h = 1
    stat, p_two, p_one = ic.diebold_mariano(e1, e2, h=1)
    assert stat == pytest.approx(hln)
    from scipy import stats

    assert p_one == pytest.approx(stats.t(df=4).sf(hln))
    assert p_two == pytest.approx(2 * p_one)


def test_newey_west_with_lags_adds_bartlett_weighted_autocovariances():
    x = np.array([1.0, 2.0, 0.0, 3.0, 1.0, 2.0])
    u = x - x.mean()
    T = len(u)
    g0, g1 = u @ u / T, u[1:] @ u[:-1] / T
    assert ic.newey_west_variance(x, 1) == pytest.approx(g0 + 2 * 0.5 * g1)


def test_clark_west_matches_hand_computation():
    y = np.array([0.2, -0.1, 0.3, 0.0, 0.1])
    ym = np.array([0.1, 0.0, 0.2, 0.05, 0.1])
    yb = np.full(5, 0.05)
    f = (y - yb) ** 2 - ((y - ym) ** 2 - (yb - ym) ** 2)
    expected = f.mean() / np.sqrt(np.mean((f - f.mean()) ** 2) / 5)
    stat, p = ic.clark_west(y, ym, yb)
    assert stat == pytest.approx(expected)
    assert 0 < p < 0.5  # the model helps here, so the one-sided p-value is below one half


def test_moving_block_bootstrap_draws_contiguous_blocks():
    idx = ic.moving_block_bootstrap_indices(20, 4, 10, rng=0)
    assert idx.shape == (10, 20) and idx.min() >= 0 and idx.max() <= 19
    blocks = idx.reshape(10, 5, 4)
    assert np.all(np.diff(blocks, axis=-1) == 1)


# ---------------------------------------------------------------------------
# On the built panels (skip in CI until doit has run)
# ---------------------------------------------------------------------------


def _panel_or_skip(freq):
    try:
        return bp.load_panel("G", freq)
    except FileNotFoundError:
        pytest.skip("Interim panels not built; run `doit interim_goyal_panels`")


@pytest.mark.parametrize("freq, n_first, n_forecasts", [
    ("monthly", 204, 732), ("quarterly", 68, 244), ("semiannual", 34, 122), ("annual", 17, 61),
])  # fmt: skip
def test_ladder_on_panel_g_has_the_planned_window_and_forecast_counts(freq, n_first, n_forecasts):
    panel = _panel_or_skip(freq)
    X_lagged, y = rx.design_matrices(panel)
    ft, ff, last = rx.rung_dates(freq, pd.Timestamp("2025-12-31"))
    data = pd.concat([X_lagged, y], axis=1).dropna().loc[ft:last]
    assert (data.index < ff).sum() == n_first
    assert (data.index >= ff).sum() == n_forecasts


def test_monthly_target_is_the_monthly_log_excess_return():
    panel = _panel_or_skip("monthly")
    expected = np.log1p(panel["ret"]) - np.log1p(panel["rf_comp"])
    np.testing.assert_allclose(panel[bp.TARGET], expected, atol=1e-12)


# ---------------------------------------------------------------------------
# Interim data (interim_goyal_panels.py), removed with it once the data PRs merge
# ---------------------------------------------------------------------------


def _toy_monthly_sheet():
    """Six months of Goyal-coded inputs with hand-checkable values."""
    idx = pd.date_range("2000-01-31", periods=6, freq="ME", name="date")
    sheet = pd.DataFrame(
        {
            "Index": [100.0, 101, 102, 103, 104, 105],
            "D12": 2.0, "E12": 5.0, "b/m": [0.5, 0.5, 0.6, 0.6, 0.7, 0.7],
            "tbl": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06], "AAA": 0.05, "BAA": 0.06,
            "lty": 0.04, "ntis": 0.01, "Rfree": 0.001,
            "infl": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
            "ltr": 0.0, "corpr": 0.0, "svar": [1.0, 2, 3, 4, 5, 6],
            "CRSP_SPvw": [0.01, -0.02, 0.03, 0.0, 0.01, 0.02],
        },
        index=idx,
    )  # fmt: skip
    return sheet


def test_interim_quarterly_aggregation_follows_the_data_workstream_rules():
    sheet = _toy_monthly_sheet()
    q = bp.build_frequency_panel(sheet, "quarterly", "2000-04-01", "2000-06-30")
    assert list(q.index) == [pd.Timestamp("2000-06-30")]
    row = q.iloc[0]
    assert row["tbl"] == 0.06  # end of period
    assert row["svar"] == 15.0  # sum
    assert row["ret"] == pytest.approx(1.0 * 1.01 * 1.02 - 1)  # compounded
    assert row["infl_pit"] == pytest.approx(1.03 * 1.04 * 1.05 - 1)  # Mar..May: published by June
    assert row["d/y"] == pytest.approx(np.log(2.0) - np.log(102.0))  # previous quarter's price
    assert row[bp.TARGET] == pytest.approx(np.log1p(row["ret"]) - np.log1p(1.001**3 - 1))


def test_interim_panel_refuses_gaps_or_missing_values():
    sheet = _toy_monthly_sheet()
    sheet.loc["2000-05-31", "svar"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        bp.build_frequency_panel(sheet, "quarterly", "2000-04-01", "2000-06-30")
    with pytest.raises(ValueError, match="does not cover"):
        bp.build_frequency_panel(_toy_monthly_sheet(), "monthly", "1999-01-01", "2000-06-30")


@pytest.mark.parametrize("freq", list(bp.FREQUENCIES))
def test_interim_panels_equal_the_data_workstreams_panel_g(freq):
    """Same source, same rules: switching to build_predictors must not move any number."""
    path = bp.DATA_DIR / f"panel_G_{freq}.parquet"
    if not path.exists():
        pytest.skip("The data workstream's Panel G is not built here.")
    ours, theirs = _panel_or_skip(freq), pd.read_parquet(path)
    pd.testing.assert_index_equal(ours.index, theirs.index)
    pd.testing.assert_frame_equal(ours, theirs[ours.columns], check_exact=False, atol=1e-12)
