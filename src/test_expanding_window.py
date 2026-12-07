"""Design unit tests for the expanding-window engine (Appendix B.6(4)).

Synthetic annual panels with known answers pin down the design: the window
ends at t - 1, the first Finance 1 window has 17 observations, standardization
uses only in-window moments, the benchmark is the prevailing mean, and
R2oos = 0 when the forecast equals the benchmark. The last two tests run on
Goyal's data once ``doit`` has built the Finance 1 panel.
"""

import numpy as np
import pandas as pd
import pytest

import build_predictors as bp
import expanding_window as ew
from models import MinNormOLS

FIRST_TRAIN, FIRST_FORECAST, LAST_FORECAST = "1948", "1965", "2021"
N_FINANCE1_ROWS = 74  # targets 1948-2021
N_FINANCE1_FORECASTS = 57  # 1965-2021
FIRST_WINDOW_SIZE = 17  # 1948-1964


class InterceptOnly:
    """The benchmark as a model: forecasts the training mean of y."""

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


def _annual_panel(seed=0):
    """Annual panel 1947-2021 with two random predictors and a random target."""
    years = pd.date_range("1947-12-31", "2021-12-31", freq="YE", name="date")
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "x1": rng.standard_normal(len(years)),
            "x2": rng.standard_normal(len(years)),
            "y": rng.standard_normal(len(years)),
        },
        index=years,
    )


def _run(panel, model, predictors=("x1", "x2"), **kwargs):
    return ew.run(
        panel,
        model,
        FIRST_FORECAST,
        target="y",
        predictors=list(predictors),
        first_train=FIRST_TRAIN,
        end=LAST_FORECAST,
        **kwargs,
    )


def test_finance1_design_has_57_forecasts_and_a_17_observation_first_window():
    """Forecasts 1965-2021; the window for 1965 holds 1948-1964, and grows by one a year."""
    out = _run(_annual_panel(), InterceptOnly())
    assert len(out) == N_FINANCE1_FORECASTS
    assert out.index[0].year == 1965 and out.index[-1].year == 2021
    assert out["n_train"].iloc[0] == FIRST_WINDOW_SIZE
    assert (out["n_train"].diff().dropna() == 1).all()


def test_benchmark_is_the_prevailing_mean_of_past_targets():
    """benchmark_t = mean of y over 1948..t-1 (footnote 17), computed directly."""
    panel = _annual_panel()
    out = _run(panel, InterceptOnly())
    y = panel["y"]
    for origin in out.index[[0, 10, -1]]:
        direct = y.loc[FIRST_TRAIN : str(origin.year - 1)].mean()
        assert out.loc[origin, "benchmark"] == pytest.approx(direct)


def test_r2oos_is_zero_when_the_forecast_equals_the_benchmark():
    """An intercept-only model forecasts the prevailing mean, so R2oos = 0 (B.6(4))."""
    out = _run(_annual_panel(), InterceptOnly())
    assert ew.r2oos(out) == pytest.approx(0.0, abs=1e-10)


class DivergedModel(InterceptOnly):
    """A model whose training diverged: it forecasts NaN."""

    def predict(self, X):
        return np.full(len(X), np.nan)


def test_a_non_finite_forecast_raises_instead_of_being_skipped():
    """A NaN forecast stops the run; r2oos would skip it and overstate R2oos."""
    with pytest.raises(FloatingPointError, match="non-finite forecast for 1965"):
        _run(_annual_panel(), DivergedModel())


def test_forecast_uses_last_years_predictors():
    """y_t = 2 x1_{t-1} + 1 is forecast exactly by OLS, which pins the lag direction."""
    panel = _annual_panel()
    panel["y"] = 2 * panel["x1"].shift(1) + 1
    out = _run(panel, MinNormOLS())
    assert ew.r2oos(out) == pytest.approx(100.0)


def test_no_future_data_changes_a_past_forecast():
    """Rewriting every value after 1980 leaves the forecasts up to 1980 unchanged.

    This covers both the window end (t - 1) and the in-window standardization:
    if any future target or future predictor moment leaked in, early forecasts
    would move.
    """
    panel = _annual_panel()
    altered = panel.copy()
    future = altered.index.year > 1980
    altered.loc[future, ["x1", "x2", "y"]] = 1e3 * np.random.default_rng(1).standard_normal(
        (future.sum(), 3)
    )
    base = _run(panel, MinNormOLS())
    moved = _run(altered, MinNormOLS())
    early = base.index.year <= 1980
    pd.testing.assert_frame_equal(base[early], moved[early])


def test_standardization_uses_only_training_moments():
    """The scaled training block has mean 0 and sd 1; the test row uses the same moments."""
    x_train = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    x_test = np.array([[4.0, 40.0]])
    train_z, test_z = ew.standardize_in_window(x_train, x_test)
    np.testing.assert_allclose(train_z.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(train_z.std(axis=0, ddof=1), 1.0)
    np.testing.assert_allclose(test_z, [[2.0, 2.0]])  # (4 - 2) / 1


def test_purge_drops_the_last_training_pairs():
    """purge=h removes h pairs from every window (design A of the extension)."""
    panel = _annual_panel()
    plain = _run(panel, InterceptOnly())
    purged = _run(panel, InterceptOnly(), purge=2)
    np.testing.assert_array_equal(purged["n_train"], plain["n_train"] - 2)
    first = purged.index[0]
    direct = panel["y"].loc[FIRST_TRAIN : str(first.year - 3)].mean()
    assert purged.loc[first, "benchmark"] == pytest.approx(direct)


def test_min_norm_ols_handles_collinear_predictors():
    """With an exact linear dependence (like d/e = d/p - e/p), OLS still fits and forecasts."""
    panel = _annual_panel()
    panel["x3"] = panel["x1"] - panel["x2"]
    out = _run(panel, MinNormOLS(), predictors=("x1", "x2", "x3"))
    assert np.isfinite(out["y_hat"]).all()


###############################################################################
## On Goyal's data (skip until `doit` has built the Finance 1 panel)
###############################################################################


def _finance1_panel_or_skip():
    path = bp.DATA_DIR / bp.finance1_file_name("G")
    if not path.exists():
        pytest.skip(f"{path.name} not found in DATA_DIR; run `doit` first.")
    return bp.load_finance1_panel("G")


def test_finance1_panel_has_74_complete_rows():
    """The replication sample: 74 targets 1948-2021, with all 16 lagged predictors."""
    panel = _finance1_panel_or_skip()
    design = ew.make_design(panel, bp.FINANCE1_TARGET, bp.FINANCE1_PREDICTORS)
    sample = design.loc[FIRST_TRAIN:LAST_FORECAST]
    assert len(sample) == N_FINANCE1_ROWS
    assert sample.notna().all().all()


def test_engine_matches_the_data_review_ols_number():
    """Engine OLS on Panel G reproduces the R2oos found in the data review (#31).

    The data review computed -81.63 on GLP's premium (bp.FINANCE1_TARGET) with
    an independent implementation in test_build_predictors.py; agreeing to 0.01
    shows the two implement the same design. The paper anchor itself
    (-81.08 +/- 2) is tested on the pipeline's results in test_finance1.py.
    """
    panel = _finance1_panel_or_skip()
    out = ew.run(
        panel,
        MinNormOLS(),
        FIRST_FORECAST,
        target=bp.FINANCE1_TARGET,
        predictors=bp.FINANCE1_PREDICTORS,
        first_train=FIRST_TRAIN,
        end=LAST_FORECAST,
    )
    assert len(out) == N_FINANCE1_FORECASTS
    assert ew.r2oos(out) == pytest.approx(-81.63, abs=0.01)
