"""Tests for run_monte_carlo_glmnet.py on a small problem (n = 100, p = 60).

They need R with the glmnet package, so they are skipped where it is not installed
(for example in CI), like tests that need WRDS credentials.
"""

import numpy as np
import pandas as pd
import pytest

import run_monte_carlo as rmc
import run_monte_carlo_glmnet as rmcg

pytestmark = pytest.mark.skipif(
    not rmcg.glmnet_available(), reason="R with the glmnet package is not installed"
)

SMALL = {"n_obs": 100, "n_features": 60, "n_replications": 3, "verbose": False}
TEST_SEED = 7


@pytest.fixture(scope="module")
def small_run():
    return rmcg.run_monte_carlo_glmnet(
        n_jobs=1, master_seed=TEST_SEED, output_path=None, **SMALL
    )


def test_output_has_the_same_columns_and_shape_as_the_python_run(small_run):
    assert list(small_run.columns) == rmc.COLUMNS
    assert len(small_run) == 3 * SMALL["n_replications"] * 2
    assert not small_run.isna().any().any()
    counts = small_run.groupby(["r2", "q", "method"]).size()
    assert (counts == SMALL["n_replications"]).all()


def test_results_do_not_depend_on_the_number_of_workers_or_chunking(small_run):
    other = rmcg.run_monte_carlo_glmnet(
        n_jobs=2, chunk_size=2, master_seed=TEST_SEED, output_path=None, **SMALL
    )
    pd.testing.assert_frame_equal(small_run, other)


def test_same_seed_gives_identical_output(small_run):
    again = rmcg.run_monte_carlo_glmnet(
        n_jobs=1, master_seed=TEST_SEED, output_path=None, **SMALL
    )
    pd.testing.assert_frame_equal(small_run, again)


def test_first_lambda_means_a_zero_fit_for_both_methods(small_run):
    """The paper's 'zero' is Delta within machine precision. With glmnet this is
    exactly the draws where CV picks the first lambda, for Ridge as well as Lasso."""
    picked_first = small_run[small_run["selected_first_lambda"]]
    assert len(picked_first) > 0, "need at least one first-lambda draw to test this"
    assert (picked_first["delta"].abs() < 1e-10).all()
    # Lasso's first fit has exactly zero coefficients. Ridge's are about 1e-37, which
    # is zero for Delta but not for a count of non-zeros, so only Lasso is checked here.
    lasso_first = picked_first[picked_first["method"] == "lasso"]
    assert (lasso_first["n_nonzero"] == 0).all()
    others = small_run[~small_run["selected_first_lambda"]]
    assert (others["delta"].abs() >= 1e-10).all()


def test_deltas_are_negative_somewhere_in_the_strong_signal_panel(small_run):
    strong = small_run[(small_run["r2"] == 0.50)]
    assert (strong["delta"] < 0).any()


def test_unavailable_r_gives_a_clear_error():
    with pytest.raises(RuntimeError, match="glmnet"):
        rmcg.run_monte_carlo_glmnet(
            rscript="definitely-not-an-r-installation", output_path=None, **SMALL
        )
