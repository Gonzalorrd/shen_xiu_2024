"""Tests for the extension (design B): the frequency-ladder design and the statistics it uses.

The design tests pin what makes design B valid: one-step-ahead targets, training
windows that end before the forecast period, the rung dates, and no overlap
between any training target and the forecast. The other tests check how the
extension calls the shared modules (``penalized.py`` and ``inference.py`` are
tested in their own files): the fits, the direction of the tests and the bands. Tests that need the built panels skip until
``doit build_panel_G`` has run, so CI runs the rest on synthetic data.
"""

import numpy as np
import pandas as pd
import pytest

import build_predictors as bp
import penalized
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
        return {"ols": rx.fit_ols(X_train, y_train)}

    out = rx.run_expanding_window(X_lagged, y, "1948-12-31", "1965-12-31", "1975-12-31", spy)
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


def test_ridge_and_lasso_get_the_same_folds_at_each_origin(monkeypatch):
    folds_seen = {}
    real_fit_cv = penalized.fit_cv

    def recording_fit_cv(X, y, method, folds="random", **kwargs):
        folds_seen[method] = folds
        return real_fit_cv(X, y, method, folds=folds, **kwargs)

    monkeypatch.setattr(penalized, "fit_cv", recording_fit_cv)
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(40, 3)), rng.normal(size=40)
    rx.make_fit_models(seed_number=0, freq="annual")(X, y, 4)
    assert set(folds_seen) == {"ridge", "lasso"}
    # The folds for one origin come only from (seed, rung, origin).
    expected = penalized.make_folds(40, "random", seed=rx.origin_seed(0, "annual", 4))
    for method in ("ridge", "lasso"):
        assert len(folds_seen[method]) == len(expected) == 10
        for (train, val), (train_ref, val_ref) in zip(folds_seen[method], expected):
            np.testing.assert_array_equal(train, train_ref)
            np.testing.assert_array_equal(val, val_ref)


def test_forecasts_are_reproducible_and_seeds_change_the_folds():
    panel = _synthetic_panel(end="1972")
    a = rx.forecast_rung(panel, "annual", seed_number=0, last_forecast=pd.Timestamp("1972-12-31"))
    b = rx.forecast_rung(panel, "annual", seed_number=0, last_forecast=pd.Timestamp("1972-12-31"))
    c = rx.forecast_rung(panel, "annual", seed_number=1, last_forecast=pd.Timestamp("1972-12-31"))
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a["lambda_lasso"], c["lambda_lasso"])  # seeds change the folds


def test_results_do_not_depend_on_the_number_of_workers(monkeypatch):
    panel = _synthetic_panel(end="1970")
    monkeypatch.setattr(rx, "load_panel", lambda panel_name, freq: panel)
    one = rx.run_all_forecasts(freqs=("annual",), n_seeds=3, n_jobs=1)
    two = rx.run_all_forecasts(freqs=("annual",), n_seeds=3, n_jobs=2)
    pd.testing.assert_frame_equal(one, two)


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
# The extension's use of the shared modules (penalized.py and inference.py are
# tested in their own files; these check how the extension calls them)
# ---------------------------------------------------------------------------


@pytest.fixture
def regression_data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 6)) * rng.uniform(0.5, 3, 6) + 2
    y = X @ np.array([0.3, 0, 0, -0.2, 0, 0]) + rng.normal(size=120)
    return X, y


def test_ols_matches_lstsq_with_intercept(regression_data):
    X, y = regression_data
    fit = rx.fit_ols(X, y)
    ref = np.linalg.lstsq(np.column_stack([np.ones(len(y)), X]), y, rcond=None)[0]
    assert fit.intercept == pytest.approx(ref[0])
    np.testing.assert_allclose(fit.coef, ref[1:])


@pytest.mark.parametrize("method", ["ridge", "lasso"])
def test_penalized_forecast_is_penalized_fit_cv_on_the_given_folds(regression_data, method):
    X, y = regression_data
    folds = penalized.make_folds(len(y), "random", seed=0)
    ref = penalized.fit_cv(X, y, method, folds=folds)
    fit = rx.fit_penalized(X, y, method, folds)
    assert fit.lambda_hat == ref.lambda_hat and fit.n_nonzero == ref.n_nonzero
    np.testing.assert_array_equal(fit.lambdas, ref.lambdas)
    np.testing.assert_allclose(fit.predict(X[:5]), ref.intercept + X[:5] @ ref.coef)


def _forecast_frame(T=80, n_seeds=3, seed=0):
    """Forecasts where Ridge tracks y, Lasso is noisy and OLS is the benchmark."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1965-01-31", periods=T, freq="ME")
    y = rng.normal(0, 1, T)
    rows = []
    for s in range(n_seeds):
        rows.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "freq": "monthly",
                    "seed": s,
                    "y": y,
                    "benchmark": 0.0,
                    "n_train": np.arange(204, 204 + T),
                    "yhat_ridge": 0.6 * y + rng.normal(0, 0.3, T),
                    "yhat_lasso": rng.normal(0, 0.5, T),
                    "yhat_ols": 0.0,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_tests_point_the_right_way_and_bands_contain_the_estimate():
    res = rx.summarize(_forecast_frame(), n_boot=200).set_index("model")
    gap = res.loc["ridge_minus_lasso"]
    # DM on e_lasso^2 - e_ridge^2: positive and significant when Ridge is more accurate.
    assert gap["r2oos"] > 0 and gap["dm_stat"] > 0 and gap["dm_pvalue"] < 0.01
    # Clark-West: Ridge beats the benchmark; OLS here equals the benchmark (p-value 1).
    assert res.at["ridge", "cw_pvalue"] < 0.01 and res.at["ols", "cw_pvalue"] == 1.0
    for m in ["ridge", "lasso", "ridge_minus_lasso"]:
        assert res.at[m, "r2oos_boot_lo"] <= res.at[m, "r2oos"] <= res.at[m, "r2oos_boot_hi"]


def test_bootstrap_band_is_reproducible():
    fc = _forecast_frame()
    a = rx.summarize(fc, n_boot=100)
    b = rx.summarize(fc, n_boot=100)
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------------------
# On the built panels (skip in CI until doit has run)
# ---------------------------------------------------------------------------


def _panel_or_skip(freq):
    try:
        return bp.load_panel("G", freq)
    except FileNotFoundError:
        pytest.skip("Panel G not built; run `doit build_panel_G`")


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
