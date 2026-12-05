"""Tests for inference.py against values computed by hand on a 5-observation example.

The expected numbers below were worked out with plain arithmetic, independently of the
module (see the comments), so a wrong formula cannot pass by agreeing with itself.
"""

import numpy as np
import pytest
from scipy import stats

import inference

# Benchmark errors e1 = 1..5, model errors e2 = 1 (T = 5).
E1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
E2 = np.ones(5)
# Loss differential d = e1^2 - e2^2 = [0, 3, 8, 15, 24]: mean 10, deviations
# [-10, -7, -2, 5, 14], gamma_0 = 374 / 5 = 74.8, gamma_1 = 144 / 5 = 28.8.
#   lags = 0: variance 74.8;   lags = 1: 74.8 + 2 * (1/2) * 28.8 = 103.6.
# DM = mean / sqrt(variance / T), times the HLN factor sqrt((T + 1 - 2h + h(h-1)/T) / T):
#   lags = 0 (h = 1): 10 / sqrt(74.8 / 5)  * sqrt(4/5)    = 2.31249
#   lags = 1 (h = 2): 10 / sqrt(103.6 / 5) * sqrt(2.4/5)  = 1.52204
DM_BY_LAGS = {0: 2.3124864503, 1: 1.5220388683}
# Clark-West: f = e1^2 - e2^2 + (e1 - e2)^2 = [0, 4, 12, 24, 40], mean 16, so
#   lags = 0: variance 211.2 -> 16 / sqrt(211.2 / 5) = 2.46183
#   lags = 1: variance 291.2 -> 16 / sqrt(291.2 / 5) = 2.09657
CW_BY_LAGS = {0: 2.4618298196, 1: 2.0965696734}


def test_newey_west_variance_matches_hand_computed_values():
    # x = 1..5: deviations [-2, -1, 0, 1, 2], gamma = (2, 0.8, -0.2).
    #   lags 0: 2;  lags 1: 2 + 2 * (1/2) * 0.8 = 2.8;
    #   lags 2: 2 + 2 * ((2/3) * 0.8 + (1/3) * (-0.2)) = 44/15.
    x = [1, 2, 3, 4, 5]
    assert inference.newey_west_variance(x, 0) == pytest.approx(2.0)
    assert inference.newey_west_variance(x, 1) == pytest.approx(2.8)
    assert inference.newey_west_variance(x, 2) == pytest.approx(44 / 15)


@pytest.mark.parametrize("lags", [0, 1])
def test_diebold_mariano_matches_hand_computed_statistic_and_pvalue(lags):
    result = inference.diebold_mariano(E1, E2, lags=lags)
    assert result.statistic == pytest.approx(DM_BY_LAGS[lags], abs=1e-9)
    # Student t with T - 1 = 4 degrees of freedom, two-sided.
    assert result.pvalue == pytest.approx(2 * stats.t.sf(DM_BY_LAGS[lags], 4))


def test_diebold_mariano_flips_sign_when_the_model_is_worse_and_alternatives_agree():
    better = inference.diebold_mariano(E1, E2)
    worse = inference.diebold_mariano(E2, E1)  # roles swapped: the "model" is now worse
    assert worse.statistic == pytest.approx(-better.statistic)
    assert worse.pvalue == pytest.approx(better.pvalue)  # two-sided p ignores the sign
    greater = inference.diebold_mariano(E1, E2, alternative="greater")
    less = inference.diebold_mariano(E1, E2, alternative="less")
    assert greater.pvalue == pytest.approx(better.pvalue / 2)
    assert greater.pvalue + less.pvalue == pytest.approx(1.0)


@pytest.mark.parametrize("lags", [0, 1])
def test_clark_west_matches_hand_computed_statistic_and_one_sided_pvalue(lags):
    result = inference.clark_west(E1, E2, lags=lags)
    assert result.statistic == pytest.approx(CW_BY_LAGS[lags], abs=1e-9)
    assert result.pvalue == pytest.approx(stats.norm.sf(CW_BY_LAGS[lags]))


def test_r2_oos_matches_hand_computed_value():
    # 1 - sum(e2^2) / sum(e1^2) = 1 - 5 / 55 = 10 / 11.
    assert inference.r2_oos(E1, E2) == pytest.approx(10 / 11)


def test_moving_blocks_are_runs_of_consecutive_observations_inside_the_sample():
    rng = np.random.default_rng(0)
    n_obs, block = 50, 7
    indices = inference.moving_block_indices(n_obs, block, rng)
    assert len(indices) == n_obs
    assert indices.min() >= 0 and indices.max() < n_obs
    # Every block (the last one is cut short) is consecutive: neighbours differ by 1.
    for start in range(0, n_obs, block):
        run = indices[start : start + block]
        assert np.all(np.diff(run) == 1)


def test_block_as_long_as_the_series_reproduces_the_series_exactly():
    """With one possible block, every resample is the original data."""
    result = inference.block_bootstrap(E1, E2, inference.r2_oos, block_length=5, n_boot=50, seed=1)
    assert np.all(result.draws == result.estimate)
    assert result.lower == result.upper == result.estimate


def test_bootstrap_resamples_the_two_error_series_together():
    """If e2 = 0.5 * e1, R^2 is 0.75 in every resample only if both use the same indices."""
    e1 = np.random.default_rng(2).normal(size=60)
    result = inference.block_bootstrap(e1, 0.5 * e1, inference.r2_oos, block_length=4, n_boot=100, seed=3)
    assert np.allclose(result.draws, 0.75)


def test_bootstrap_interval_contains_the_estimate_and_is_reproducible():
    rng = np.random.default_rng(4)
    e1 = rng.normal(size=200)
    e2 = 0.9 * e1 + 0.3 * rng.normal(size=200)
    first = inference.block_bootstrap(e1, e2, inference.r2_oos, block_length=5, n_boot=300, seed=5)
    again = inference.block_bootstrap(e1, e2, inference.r2_oos, block_length=5, n_boot=300, seed=5)
    other = inference.block_bootstrap(e1, e2, inference.r2_oos, block_length=5, n_boot=300, seed=6)
    assert first.lower < first.estimate < first.upper
    assert np.array_equal(first.draws, again.draws)
    assert not np.array_equal(first.draws, other.draws)


@pytest.mark.parametrize(
    "call",
    [
        lambda: inference.diebold_mariano([1, 2, 3], [1, 2]),  # different lengths
        lambda: inference.diebold_mariano([1, 2, np.nan], [1, 2, 3]),  # missing value
        lambda: inference.diebold_mariano(E1, E2, lags=5),  # lags >= T
        lambda: inference.diebold_mariano(E1, E2, alternative="both"),
        lambda: inference.diebold_mariano(E1, E1),  # identical errors: constant differential
        lambda: inference.newey_west_variance(E1, -1),  # negative lags
        lambda: inference.block_bootstrap(E1, E2, inference.r2_oos, block_length=9),  # block > T
        lambda: inference.block_bootstrap(E1, E2, inference.r2_oos, block_length=2, level=1.0),
    ],
)
def test_invalid_inputs_raise_a_clear_error(call):
    with pytest.raises(ValueError):
        call()
