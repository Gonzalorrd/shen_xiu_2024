"""Tests for run_monte_carlo.py on a small problem (n = 100, p = 60, 3 replications)
so they run in seconds in CI. The full 1,000-replication run is checked against the
paper in test_monte_carlo_tolerances.py."""

import numpy as np
import pandas as pd
import pytest

import penalized
import run_monte_carlo as rmc
import simulate_dgp

SMALL = {"n_obs": 100, "n_features": 60, "n_replications": 3, "verbose": False}
TEST_SEED = 7


@pytest.fixture(scope="module")
def small_run():
    return rmc.run_monte_carlo(n_jobs=1, master_seed=TEST_SEED, output_path=None, **SMALL)


def test_output_has_one_row_per_panel_replication_and_method(small_run):
    assert list(small_run.columns) == rmc.COLUMNS
    assert len(small_run) == 3 * SMALL["n_replications"] * 2
    panels = small_run[["r2", "q"]].drop_duplicates().itertuples(index=False)
    assert sorted(map(tuple, panels)) == sorted(rmc.PANELS)
    assert set(small_run["method"]) == {"ridge", "lasso"}
    assert not small_run.isna().any().any()
    counts = small_run.groupby(["r2", "q", "method"]).size()
    assert (counts == SMALL["n_replications"]).all()


def test_every_row_records_the_seed_it_was_drawn_with(small_run):
    assert set(small_run["master_seed"]) == {TEST_SEED}


def test_results_do_not_depend_on_the_number_of_workers(small_run):
    """Appendix A.4: the output is identical for any number of parallel workers."""
    two_workers = rmc.run_monte_carlo(
        n_jobs=2, master_seed=TEST_SEED, output_path=None, **SMALL
    )
    pd.testing.assert_frame_equal(small_run, two_workers)


def test_same_seed_gives_identical_output_and_another_seed_does_not(small_run):
    again = rmc.run_monte_carlo(n_jobs=1, master_seed=TEST_SEED, output_path=None, **SMALL)
    other = rmc.run_monte_carlo(n_jobs=1, master_seed=TEST_SEED + 1, output_path=None, **SMALL)
    pd.testing.assert_frame_equal(small_run, again)
    assert not np.array_equal(small_run["delta"], other["delta"])


def test_output_is_saved_as_parquet_and_reloads_identically(tmp_path):
    path = tmp_path / "deltas.parquet"
    saved = rmc.run_monte_carlo(
        n_jobs=1, master_seed=TEST_SEED, output_path=path, **SMALL
    )
    pd.testing.assert_frame_equal(saved, pd.read_parquet(path))


def test_fold_partition_is_shared_per_replication_and_differs_across_replications():
    first = rmc.replication_folds(100, TEST_SEED, 0, 5)
    again = rmc.replication_folds(100, TEST_SEED, 0, 5)
    other_replication = rmc.replication_folds(100, TEST_SEED, 0, 6)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(first, again))
    assert not all(np.array_equal(a[1], b[1]) for a, b in zip(first, other_replication))


def test_rows_match_a_manual_run_with_the_same_pieces(small_run):
    """Rebuild one ridge row from the public pieces (DGP, shared folds, fit_cv,
    equation 8) to check the wiring: panel parameters, tau, and the folds."""
    panel_index, replication = 2, 1
    r2, q = rmc.PANELS[panel_index]
    design = simulate_dgp.make_fixed_design(TEST_SEED, 100, 60)
    tau = simulate_dgp.signal_strength_tau(r2, design)
    sample = simulate_dgp.simulate_sample(
        design, tau, q, simulate_dgp.replication_seed(TEST_SEED, panel_index, replication)
    )
    folds = rmc.replication_folds(100, TEST_SEED, panel_index, replication)
    fit = penalized.fit_cv(sample.X, sample.y, "ridge", folds=folds)
    expected = simulate_dgp.relative_error(fit.coef, design, tau, sample.beta0)

    row = small_run[
        (small_run["r2"] == r2)
        & (small_run["q"] == q)
        & (small_run["method"] == "ridge")
        & (small_run["replication"] == replication)
    ]
    assert len(row) == 1
    assert row["delta"].iloc[0] == pytest.approx(expected, rel=1e-9)
    assert row["lambda_hat"].iloc[0] == pytest.approx(fit.lambda_hat)


def test_lasso_that_picks_the_first_lambda_has_no_coefficients_and_zero_delta(small_run):
    lasso = small_run[small_run["method"] == "lasso"]
    first = lasso[lasso["selected_first_lambda"]]
    # "Zero" is zero to machine precision, as in the paper: at the largest lambda one
    # predictor sits exactly on the threshold and the solver can leave ~1e-17 behind.
    assert (first["n_nonzero"] <= 1).all()
    assert (first["delta"].abs() < 1e-10).all()
