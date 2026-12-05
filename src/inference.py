"""Statistical tests to compare forecasts: Diebold-Mariano (HLN), Clark-West, bootstrap.

Shared by the Finance 1 replication and the extension. Every function takes forecast
ERRORS (actual minus forecast), one value per forecast origin, and returns a statistic
and a p-value (or an interval).

Convention used everywhere:
    e1  errors of the BENCHMARK (for example the historical mean)
    e2  errors of the MODEL being tested against it
so a positive statistic means the model forecasts better than the benchmark.

``lags`` is the number of autocovariances in the Newey-West variance. For an
h-step-ahead forecast the errors are correlated up to h - 1 lags, so use
``lags = h - 1`` (``lags = 0`` for one-step-ahead forecasts).

Contents:
    newey_west_variance  long-run variance with Bartlett weights
    diebold_mariano      equal squared-error accuracy, with the Harvey-Leybourne-Newbold
                         (1997) small-sample correction and Student t p-values
    clark_west           Clark and West (2007) test for NESTED models, one-sided
    r2_oos               out-of-sample R^2 of the model against the benchmark
    block_bootstrap      moving-block bootstrap of any statistic of (e1, e2)
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

ALTERNATIVES = ("two-sided", "greater", "less")


@dataclass(frozen=True)
class InferenceResult:
    """A test statistic and its p-value."""

    statistic: float
    pvalue: float


@dataclass(frozen=True)
class BootstrapResult:
    """Point estimate, percentile interval and all bootstrap draws of a statistic."""

    estimate: float
    lower: float
    upper: float
    draws: np.ndarray


def _as_error_pair(e1, e2):
    """Both error vectors as 1-d float arrays of equal length, with finite values."""
    e1 = np.asarray(e1, dtype=float)
    e2 = np.asarray(e2, dtype=float)
    if e1.ndim != 1 or e2.ndim != 1:
        raise ValueError("e1 and e2 must be one-dimensional")
    if len(e1) != len(e2):
        raise ValueError(f"e1 and e2 must have the same length, got {len(e1)} and {len(e2)}")
    if not (np.isfinite(e1).all() and np.isfinite(e2).all()):
        raise ValueError("e1 and e2 must not contain NaN or infinite values")
    return e1, e2


def _check_lags(lags, n_obs):
    if lags < 0 or lags >= n_obs:
        raise ValueError(f"lags must be between 0 and {n_obs - 1}, got {lags}")


def newey_west_variance(x, lags):
    """Long-run variance of ``x`` with Bartlett weights (Newey and West, 1987).

        gamma_0 + 2 * sum_{j=1..lags} (1 - j / (lags + 1)) * gamma_j,
        gamma_j = (1 / T) * sum_{t=j+1..T} (x_t - mean)(x_{t-j} - mean).

    The variance of the sample mean is this number divided by T. The Bartlett
    weights keep it non-negative.
    """
    x = np.asarray(x, dtype=float)
    n_obs = len(x)
    _check_lags(lags, n_obs)
    centered = x - x.mean()
    variance = centered @ centered / n_obs
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        autocovariance = centered[lag:] @ centered[:-lag] / n_obs
        variance += 2 * weight * autocovariance
    return float(variance)


def _mean_over_standard_error(series, lags):
    """Mean of ``series`` divided by its Newey-West standard error."""
    variance = newey_west_variance(series, lags)
    if variance <= 0:
        raise ValueError("the long-run variance is zero: the loss differential is constant")
    return float(series.mean() / math.sqrt(variance / len(series)))


def diebold_mariano(e1, e2, lags=0, alternative="two-sided"):
    """Diebold-Mariano test of equal squared-error accuracy, with the HLN correction.

    Loss differential d_t = e1_t^2 - e2_t^2 (positive when the model is better).
    H0: E[d_t] = 0. The statistic is the mean of d over its Newey-West standard
    error, multiplied by the Harvey, Leybourne and Newbold (1997) factor

        sqrt((T + 1 - 2h + h (h - 1) / T) / T),   h = lags + 1,

    and compared with a Student t distribution with T - 1 degrees of freedom.
    ``alternative``: "two-sided", "greater" (model better) or "less" (model worse).
    """
    if alternative not in ALTERNATIVES:
        raise ValueError(f"alternative must be one of {ALTERNATIVES}, got {alternative!r}")
    e1, e2 = _as_error_pair(e1, e2)
    n_obs = len(e1)
    _check_lags(lags, n_obs)
    horizon = lags + 1
    correction = math.sqrt((n_obs + 1 - 2 * horizon + horizon * (horizon - 1) / n_obs) / n_obs)
    statistic = correction * _mean_over_standard_error(e1**2 - e2**2, lags)
    dof = n_obs - 1
    if alternative == "two-sided":
        pvalue = 2 * stats.t.sf(abs(statistic), dof)
    elif alternative == "greater":
        pvalue = stats.t.sf(statistic, dof)
    else:
        pvalue = stats.t.cdf(statistic, dof)
    return InferenceResult(float(statistic), float(pvalue))


def clark_west(e1, e2, lags=0):
    """Clark-West (2007) test that a larger model beats a nested benchmark.

    Under the null that the benchmark is the true model, the larger model's squared
    error is inflated by estimation noise, so the plain MSPE comparison is biased
    against it. Clark and West subtract that noise:

        f_t = e1_t^2 - (e2_t^2 - (yhat1_t - yhat2_t)^2),   yhat1 - yhat2 = e2 - e1.

    The statistic is the mean of f over its Newey-West standard error. The test is
    one-sided (H1: the model is better) with a standard normal p-value.
    """
    e1, e2 = _as_error_pair(e1, e2)
    _check_lags(lags, len(e1))
    adjusted = e1**2 - e2**2 + (e1 - e2) ** 2
    statistic = _mean_over_standard_error(adjusted, lags)
    return InferenceResult(float(statistic), float(stats.norm.sf(statistic)))


def r2_oos(e1, e2):
    """Out-of-sample R^2 of the model against the benchmark: 1 - sum(e2^2) / sum(e1^2)."""
    e1, e2 = _as_error_pair(e1, e2)
    return float(1 - np.sum(e2**2) / np.sum(e1**2))


def moving_block_indices(n_obs, block_length, rng):
    """Indices of one moving-block resample of a series of length ``n_obs``.

    Draws ceil(n_obs / block_length) starting points uniformly among the
    n_obs - block_length + 1 overlapping blocks, joins the blocks, and cuts the
    result to ``n_obs`` values.
    """
    if not 1 <= block_length <= n_obs:
        raise ValueError(f"block_length must be between 1 and {n_obs}, got {block_length}")
    n_blocks = math.ceil(n_obs / block_length)
    starts = rng.integers(0, n_obs - block_length + 1, size=n_blocks)
    indices = (starts[:, None] + np.arange(block_length)[None, :]).ravel()
    return indices[:n_obs]


def block_bootstrap(e1, e2, statistic, block_length, n_boot=2000, level=0.95, seed=None):
    """Moving-block bootstrap of ``statistic(e1, e2)``, for example ``r2_oos``.

    Blocks keep the serial dependence of the errors, and e1 and e2 are resampled
    TOGETHER (same indices) so the link between the two forecasts is preserved.
    Returns the estimate on the original data and the percentile interval at
    ``level`` (for example 0.95 gives the 2.5th and 97.5th percentiles).
    ``seed`` is an int or a numpy SeedSequence; the same seed gives the same draws.
    """
    if not 0 < level < 1:
        raise ValueError(f"level must be strictly between 0 and 1, got {level}")
    e1, e2 = _as_error_pair(e1, e2)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for draw in range(n_boot):
        indices = moving_block_indices(len(e1), block_length, rng)
        draws[draw] = statistic(e1[indices], e2[indices])
    tail = (1 - level) / 2
    lower, upper = np.quantile(draws, [tail, 1 - tail])
    return BootstrapResult(
        estimate=float(statistic(e1, e2)),
        lower=float(lower),
        upper=float(upper),
        draws=draws,
    )
