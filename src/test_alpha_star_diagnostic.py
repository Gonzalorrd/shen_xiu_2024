"""Tests for alpha_star_diagnostic.py: the code, not where Delta is centered.

Appendix A.6 (item 4) makes the n = 500 result a diagnostic, so nothing here sets a
tolerance on how close Delta is to alpha*. These tests check the pieces: the paper's
Ridge against scikit-learn, the formula of Theorem 2 against its own optimum, the limit
lambda -> infinity, and reproducibility.
"""

import numpy as np
import pytest
from sklearn.linear_model import Ridge

import alpha_star_diagnostic as asd
import simulate_dgp

TEST_SEED = 4242
SMALL = {"n_obs": 100, "n_features": 60, "n_replications": 3}


@pytest.fixture(scope="module")
def design():
    return simulate_dgp.make_fixed_design(TEST_SEED, 100, 60)


@pytest.fixture(scope="module")
def constants(design):
    return asd.design_constants(design)


def test_paper_ridge_matches_scikit_learn_without_intercept(design):
    """(1/n)||y - Xb||^2 + (p lam_n / n)||b||^2 is scikit-learn's Ridge with alpha = p lam_n."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((100, 60))
    y = rng.standard_normal(100)
    lambda_n = 0.37
    ours = asd.ridge_paper(X, y, lambda_n)
    reference = Ridge(alpha=60 * lambda_n, fit_intercept=False).fit(X, y).coef_
    np.testing.assert_allclose(ours, reference, rtol=1e-8, atol=1e-10)


def test_paper_ridge_shrinks_to_zero_as_the_tuning_grows():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((100, 60))
    y = rng.standard_normal(100)
    assert np.linalg.norm(asd.ridge_paper(X, y, 1e8)) < 1e-4 * np.linalg.norm(
        asd.ridge_paper(X, y, 1e-2)
    )


def test_constants_match_their_definitions_on_a_small_design(design, constants):
    n, p = design.n_obs, design.n_features
    noise = design.eps_scale**2
    assert constants["sigma_x2"] == pytest.approx(np.trace(design.sigma2) / p)
    assert constants["sigma_eps2"] == pytest.approx(noise.mean())
    # Sigma1 has a unit diagonal, so theta1 is exactly 1.
    assert constants["theta1"] == pytest.approx(1.0, abs=1e-12)
    assert constants["theta2"] * constants["sigma_x2"] ** 2 == pytest.approx(
        np.trace(design.sigma2 @ design.sigma2) / p
    )
    assert constants["sigma_beta2"] == simulate_dgp.SIGMA_BETA2


def test_alpha_star_is_smallest_at_the_optimal_lambda_and_equals_its_closed_form(constants):
    lam_opt = asd.optimal_lambda(constants)
    grid = lam_opt * np.linspace(0.2, 5, 481)
    values = asd.alpha_star(grid, constants)
    assert grid[np.argmin(values)] == pytest.approx(lam_opt, rel=0.01)
    c = constants
    closed_form = -c["theta2"] * c["sigma_x2"] ** 2 * c["sigma_beta2"] ** 2 / (
        c["sigma_eps2"] * c["theta1"]
    )
    assert asd.alpha_star(lam_opt, constants) == pytest.approx(closed_form, rel=1e-12)
    assert closed_form < 0


def test_alpha_star_has_the_limits_the_paper_states(constants):
    """+infinity as lambda -> 0 (Corollary 1) and 0 from below as lambda -> infinity."""
    assert asd.alpha_star(1e-4, constants) > 1e3
    far = asd.alpha_star(1e6, constants)
    assert far < 0 and abs(far) < 1e-5


def test_nominal_value_is_minus_theta2_when_the_other_constants_are_one():
    ones = {"sigma_x2": 1.0, "sigma_eps2": 1.0, "sigma_beta2": 1.0, "theta1": 1.0, "theta2": 13 / 12}
    assert asd.alpha_star(asd.optimal_lambda(ones), ones) == pytest.approx(
        asd.NOMINAL_ALPHA_STAR
    )


def test_diagnostic_output_shape_and_reproducibility():
    draws, _ = asd.run_diagnostic(master_seed=TEST_SEED, **SMALL)
    again, _ = asd.run_diagnostic(master_seed=TEST_SEED, **SMALL)
    other, _ = asd.run_diagnostic(master_seed=TEST_SEED + 1, **SMALL)
    assert len(draws) == 3 * SMALL["n_replications"]
    assert list(draws.columns) == ["r2", "q", "replication", "delta"]
    assert not draws.isna().any().any()
    assert draws.equals(again)
    assert not np.allclose(draws["delta"], other["delta"])


def test_summary_has_one_row_per_panel_and_alpha_star_only_where_the_theorem_applies():
    draws, constants = asd.run_diagnostic(master_seed=TEST_SEED, **SMALL)
    summary = asd.summarize(draws, constants)
    assert len(summary) == 3
    assert (summary["n_draws"] == SMALL["n_replications"]).all()
    assert (summary["q1"] <= summary["median"]).all() and (summary["median"] <= summary["q3"]).all()
    # The standard error of the mean is the standard deviation over sqrt(draws).
    first = draws[(draws["r2"] == 0.05) & (draws["q"] == 0.2)]["delta"]
    assert summary["mean_se"].iloc[0] == pytest.approx(first.std(ddof=1) / np.sqrt(len(first)))
    assert (summary["mean_se"] > 0).all()
    theory = asd.alpha_star(asd.optimal_lambda(constants), constants)
    weak = summary[summary["weak_signal"]]
    strong = summary[~summary["weak_signal"]]
    # Panels A and B (R^2 = 5%) are weak-signal cases; panel C (R^2 = 50%) is not.
    assert list(weak["r2"]) == [0.05, 0.05] and list(strong["r2"]) == [0.50]
    assert weak["alpha_star_realized"].eq(theory).all()
    assert weak["alpha_star_nominal"].eq(asd.NOMINAL_ALPHA_STAR).all()
    assert strong[["alpha_star_realized", "alpha_star_nominal"]].isna().all().all()
