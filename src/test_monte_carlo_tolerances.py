"""Pre-registered tolerances for the Figure 5 / Table 1 replication (Appendix A.6).

This file is committed BEFORE any code that produces the Monte Carlo results, so
the git history shows the tolerances were fixed before we saw our numbers. Do not
loosen a tolerance after a run: if a result falls outside, report the gap.

Target: Table 1 of Shen & Xiu (2024), p. 26, which summarizes the same 1,000
Monte Carlo draws as Figure 5 (n = 500, p = 300, 10-fold CV).

Input contract with ``run_monte_carlo.py`` and ``run_monte_carlo_glmnet.py``: a
parquet file with one row per (panel, method, replication) and columns

    r2          float   population R^2 of the panel (0.05 or 0.50)
    q           float   share of non-zero coefficients (0.2 or 0.8)
    method      str     "ridge" or "lasso"
    replication int     0 ... 999
    delta       float   relative error vs. the zero predictor (equation 8)
    selected_first_lambda
                bool    CV picked the first (largest) lambda on the path

Why a flag instead of "delta == 0": when CV picks the first lambda, the fit is the
null model (all coefficients zero) and delta is 0 up to rounding noise, which is
why delta values within DELTA_ZERO_TOL of 0 are set to 0 before the quartiles are
taken. The flag counts those draws for both methods in the same way. We believe
the paper's Ridge #Zero counts (97 and 88) are draws where CV picked the first
lambda. This definition was set before any Monte Carlo result existed.

Which run decides. The same tolerances are applied to two runs of the same Monte
Carlo (same draws, same folds): the real glmnet (R), the package the paper used, and
our Python solver (penalized.py). The verdict in the report is glmnet's; the Python
run is reported next to it. We wrote that designation after seeing the first runs.
No tolerance depends on the run, and none was changed after any result.

The two draws files are committed in data_manual/, so a missing file is an error in
test_each_run_was_drawn_with_the_seed_in_settings; the other tests skip if it is absent.
"""

import numpy as np
import pandas as pd
import pytest

from settings import MC_GLMNET_DRAWS, MC_PYTHON_DRAWS, MC_SEED

# The same tolerances are applied to two runs of the same Monte Carlo (same data, same
# folds): one fitted with the real glmnet (R), the package the paper used, and one with
# our Python penalized.py. Both are reported; neither tolerance depends on the run.
DELTAS_PATHS = {
    "glmnet": MC_GLMNET_DRAWS,
    "python": MC_PYTHON_DRAWS,
}
DELTAS_PATH = DELTAS_PATHS["python"]  # kept for readers of the contract below

N_REPLICATIONS = 1000

# Delta is exactly 0 when CV picks the first lambda (null model), but a fit can come
# out at about 1e-15 from rounding. Values this close to 0 are set to 0 before the
# quartiles, so the check "Lasso median >= 0" does not fail on noise. This is
# numerical hygiene, not a tolerance on the paper's numbers.
DELTA_ZERO_TOL = 1e-10

# ---------------------------------------------------------------------------
# Paper's Table 1: (q, R2) -> {method: (Q1, Q2, Q3, #Zero)}
# ---------------------------------------------------------------------------
PAPER_TABLE_1 = {
    (0.2, 0.05): {
        "lasso": (-0.127, 0.000, 0.521, 360),
        "ridge": (-0.992, -0.501, -0.129, 97),
    },
    (0.8, 0.05): {
        "lasso": (0.000, 0.000, 0.975, 400),
        "ridge": (-0.918, -0.541, -0.169, 88),
    },
    (0.2, 0.50): {
        "lasso": (-0.508, -0.414, -0.331, 0),
        "ridge": (-0.375, -0.300, -0.233, 0),
    },
}

# ---------------------------------------------------------------------------
# Frozen tolerances (Appendix A.6)
# ---------------------------------------------------------------------------
# A quartile of 1,000 draws has a Monte Carlo standard error of about 0.03 for
# Ridge, so 0.10 is about 3 standard errors.
QUARTILE_TOL = 0.10
# Lasso's Q3 sits in a long right tail when R2 = 5%, so it is much noisier.
LASSO_Q3_WEAK_SIGNAL_TOL = 0.25
# #Zero is a binomial count: 3 * sqrt(1000 * p * (1 - p)) is about 46 for Lasso
# (p near 0.36-0.40) and 28 for Ridge (p near 0.09-0.10).
ZERO_COUNT_TOL = {"lasso": 46, "ridge": 28}
# When the paper reports 0 zeros the binomial formula gives 0, so use a floor.
ZERO_COUNT_TOL_FLOOR = 5
# A "zero" is a draw where CV shrank the fit as far as the path allows, i.e. it
# picked the first (largest) lambda. See the module docstring for why.


def quartile_tolerance(method, quartile_index, r2):
    """Tolerance for one quartile (0 = Q1, 1 = Q2, 2 = Q3) of one method."""
    is_lasso_q3_weak_signal = method == "lasso" and quartile_index == 2 and r2 < 0.5
    return LASSO_Q3_WEAK_SIGNAL_TOL if is_lasso_q3_weak_signal else QUARTILE_TOL


def zero_count_tolerance(method, paper_count):
    """Tolerance for #Zero: the binomial band, never smaller than the floor."""
    tolerance = ZERO_COUNT_TOL[method]
    if paper_count == 0:
        return ZERO_COUNT_TOL_FLOOR
    return tolerance


def summarize_deltas(deltas, selected_first_lambda):
    """Return (Q1, Q2, Q3, #Zero): quartiles of the relative errors and the
    number of draws where CV picked the first lambda on the path."""
    deltas = np.asarray(deltas, dtype=float)
    deltas = np.where(np.abs(deltas) <= DELTA_ZERO_TOL, 0.0, deltas)
    q1, q2, q3 = np.quantile(deltas, [0.25, 0.50, 0.75])
    n_zero = int(np.sum(selected_first_lambda))
    return q1, q2, q3, n_zero


@pytest.fixture(scope="module", params=list(DELTAS_PATHS))
def our_table_1(request):
    """Our Table 1 as {(q, r2): {method: (Q1, Q2, Q3, #Zero)}}, from raw draws."""
    path = DELTAS_PATHS[request.param]
    if not path.exists():
        pytest.skip(f"{path} not found: run the Monte Carlo first")
    draws = pd.read_parquet(path)
    table = {}
    for (q, r2, method), group in draws.groupby(["q", "r2", "method"]):
        table.setdefault((q, r2), {})[method] = summarize_deltas(
            group["delta"].to_numpy(), group["selected_first_lambda"].to_numpy()
        )
    return table


# ---------------------------------------------------------------------------
# Check of the output files themselves (not marked ``replication``)
#
# A file with the wrong number of draws is a bug in the Monte Carlo code, not a
# finding about the paper, so this runs in ``run_pytest`` (when the file exists)
# and a failure is an error there, not a report in ``replication_check``.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("run", list(DELTAS_PATHS))
def test_each_run_has_every_panel_and_method_with_the_expected_number_of_draws(run):
    path = DELTAS_PATHS[run]
    if not path.exists():
        pytest.skip(f"{path} not found: run the Monte Carlo first")
    draws = pd.read_parquet(path)
    counts = draws.groupby(["q", "r2", "method"]).size()
    expected_cells = {
        (q, r2, method) for (q, r2), methods in PAPER_TABLE_1.items() for method in methods
    }
    assert set(counts.index) == expected_cells
    assert (counts == N_REPLICATIONS).all(), counts[counts != N_REPLICATIONS].to_dict()


@pytest.mark.parametrize("run", list(DELTAS_PATHS))
def test_each_run_was_drawn_with_the_seed_in_settings(run):
    """The draws are committed and doit does not rerun them when the seed changes, so
    this is what catches draws left over from another seed (and a missing file)."""
    path = DELTAS_PATHS[run]
    assert path.exists(), f"{path} is missing: it is committed, restore it or rerun the Monte Carlo"
    seeds = set(pd.read_parquet(path)["master_seed"])
    assert seeds == {MC_SEED}, f"{path.name} was drawn with seed(s) {seeds}, settings.MC_SEED is {MC_SEED}"


# ---------------------------------------------------------------------------
# Tests that need the Monte Carlo results
#
# These carry the ``replication`` marker. A failure here is a finding about how well
# we replicate the paper, not a bug in the code, so the normal test run
# (``pytest -m "not replication"``) leaves them out and the pipeline reports them
# separately. The marker changes where the tests run, never what they require.
# ---------------------------------------------------------------------------
@pytest.mark.replication
@pytest.mark.parametrize("panel", list(PAPER_TABLE_1))
@pytest.mark.parametrize("method", ["lasso", "ridge"])
def test_quartiles_match_paper_table_1(our_table_1, panel, method):
    """Each quartile is within the frozen tolerance of the paper's Table 1."""
    _, r2 = panel
    ours = our_table_1[panel][method]
    paper = PAPER_TABLE_1[panel][method]
    for i, name in enumerate(["Q1", "Q2", "Q3"]):
        tol = quartile_tolerance(method, i, r2)
        assert abs(ours[i] - paper[i]) <= tol, (
            f"{method} {name} at (q, R2) = {panel}: ours {ours[i]:.3f}, "
            f"paper {paper[i]:.3f}, tolerance {tol}"
        )


@pytest.mark.replication
@pytest.mark.parametrize("panel", list(PAPER_TABLE_1))
@pytest.mark.parametrize("method", ["lasso", "ridge"])
def test_zero_counts_match_paper_table_1(our_table_1, panel, method):
    """#Zero (CV picks the zero predictor) is within its binomial band."""
    ours = our_table_1[panel][method][3]
    paper = PAPER_TABLE_1[panel][method][3]
    tol = zero_count_tolerance(method, paper)
    assert abs(ours - paper) <= tol, (
        f"{method} #Zero at (q, R2) = {panel}: ours {ours}, paper {paper}, "
        f"tolerance {tol}"
    )


@pytest.mark.replication
@pytest.mark.parametrize("q", [0.2, 0.8])
def test_weak_signal_ridge_beats_zero_and_lasso_does_not(our_table_1, q):
    """The paper's claim: at R2 = 5%, Ridge median < 0, Lasso median >= 0."""
    ridge = our_table_1[(q, 0.05)]["ridge"]
    lasso = our_table_1[(q, 0.05)]["lasso"]
    assert ridge[1] < 0, f"Ridge median should be below zero, got {ridge[1]:.3f}"
    assert lasso[1] >= 0, f"Lasso median should be >= 0, got {lasso[1]:.3f}"
    assert lasso[3] > ridge[3], "Lasso should have more #Zero draws than Ridge"


@pytest.mark.replication
def test_strong_signal_both_methods_beat_zero(our_table_1):
    """Control panel (R2 = 50%): both methods beat zero in at least 75% of draws."""
    for method in ["ridge", "lasso"]:
        q3 = our_table_1[(0.2, 0.50)][method][2]
        assert q3 < 0, f"{method} Q3 should be below zero at R2 = 50%, got {q3:.3f}"


# ---------------------------------------------------------------------------
# Tests of the tolerance rules themselves (no results needed, always run)
# ---------------------------------------------------------------------------
def test_paper_table_1_is_internally_consistent():
    """Typo guard on the transcribed table: quartiles are ordered, counts valid."""
    for panel, methods in PAPER_TABLE_1.items():
        for method, (q1, q2, q3, n_zero) in methods.items():
            assert q1 <= q2 <= q3, f"{method} quartiles not ordered at {panel}"
            assert 0 <= n_zero <= N_REPLICATIONS


def test_tolerance_rules():
    """Frozen rules: wider Lasso Q3 only at weak signal, floor of 5 on #Zero."""
    assert quartile_tolerance("lasso", 2, 0.05) == LASSO_Q3_WEAK_SIGNAL_TOL
    assert quartile_tolerance("lasso", 2, 0.50) == QUARTILE_TOL
    assert quartile_tolerance("ridge", 2, 0.05) == QUARTILE_TOL
    assert quartile_tolerance("lasso", 0, 0.05) == QUARTILE_TOL
    assert zero_count_tolerance("lasso", 360) == 46
    assert zero_count_tolerance("ridge", 97) == 28
    assert zero_count_tolerance("lasso", 0) == ZERO_COUNT_TOL_FLOOR


def test_summarize_deltas_counts_first_lambda_draws():
    """#Zero counts draws that picked the first lambda, even if delta is not
    exactly 0 (as for Ridge), and the quartiles come from delta alone."""
    deltas = np.array([-1.0, -0.001, 0.002, 0.0, 2.0])
    first_lambda = np.array([False, True, True, True, False])
    q1, q2, q3, n_zero = summarize_deltas(deltas, first_lambda)
    assert n_zero == 3
    assert (q1, q2, q3) == (-0.001, 0.0, 0.002)


def test_rounding_noise_around_zero_does_not_change_the_quartiles():
    """Null-model draws can show delta = -1e-15 instead of 0. They count as 0, so the
    quartiles equal those of the exact values; a real small value is left alone."""
    exact = np.array([-0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3])
    noisy = np.array([-0.5, -1e-15, 1e-15, 0.0, -3e-16, 5e-14, 0.3])
    flags = np.zeros(7, dtype=bool)
    assert summarize_deltas(noisy, flags) == summarize_deltas(exact, flags)
    assert summarize_deltas(noisy, flags)[1] == 0.0  # median is 0, not -1e-15

    real = np.array([-0.5, 0.0, 0.0, 1e-6, 1e-6, 1e-6, 0.3])
    assert summarize_deltas(real, flags)[1] == 1e-6  # not snapped to 0
