"""Tests for simulate_dgp.py (Appendix A.6, item 3: DGP unit tests).

The tolerances below were derived from the theoretical standard error of each
quantity (about 3 standard errors) and written down before running the tests.
If a result falls outside, report the gap; do not loosen the tolerance.
"""

import numpy as np
import pytest

import simulate_dgp

TEST_SEED = 12345
N_REPLICATIONS = 300

# Constants of the design the paper states (Section 3.1).
TRACE_SIGMA2_TARGET, TRACE_SIGMA2_TOL = 1.0, 0.05
THETA2_TARGET, THETA2_TOL = 13 / 12, 0.10
THETA3_TARGET, THETA3_TOL = 5 / 3, 0.01
# Averages over replications.
NONZERO_SHARE_TOL = 0.01
BETA_NORM_OVER_TAU_TARGET, BETA_NORM_OVER_TAU_TOL = 1.0, 0.05
REALIZED_R2_TOL = 0.02
NOISE_VARIANCE_TARGET, NOISE_VARIANCE_TOL = 1.0, 0.02

PANELS = [(0.05, 0.2), (0.05, 0.8), (0.50, 0.2)]


@pytest.fixture(scope="module")
def design():
    return simulate_dgp.make_fixed_design(TEST_SEED)


def test_design_has_the_papers_dimensions(design):
    assert (design.n_obs, design.n_features) == (500, 300)
    assert design.sigma2.shape == (300, 300)
    assert design.sigma1.shape == (500, 500)


def test_sigma2_trace_over_p_is_close_to_one(design):
    value = np.trace(design.sigma2) / design.n_features
    assert value == pytest.approx(TRACE_SIGMA2_TARGET, abs=TRACE_SIGMA2_TOL)


def test_theta2_is_close_to_13_over_12(design):
    value = np.trace(design.sigma2 @ design.sigma2) / design.n_features
    assert value == pytest.approx(THETA2_TARGET, abs=THETA2_TOL)


def test_trace_of_sigma1_squared_over_n_is_close_to_5_over_3(design):
    value = np.trace(design.sigma1 @ design.sigma1) / design.n_obs
    assert value == pytest.approx(THETA3_TARGET, abs=THETA3_TOL)


def test_sigma2_eigenvalues_are_uniform_draws_in_the_stated_range(design):
    """Sigma2 = Q diag(l) Q' with l in [0.5, 1.5]: if Q is orthogonal, the
    eigenvalues of Sigma2 are exactly l, so they must lie in that range."""
    eigenvalues = np.linalg.eigvalsh(design.sigma2)
    assert np.allclose(design.sigma2, design.sigma2.T)
    assert eigenvalues.min() >= 0.5 - 1e-9
    assert eigenvalues.max() <= 1.5 + 1e-9


def test_sigma2_sqrt_squares_back_to_sigma2(design):
    assert np.allclose(design.sigma2_sqrt @ design.sigma2_sqrt, design.sigma2)


def test_sigma1_cholesky_factor_reproduces_the_ar1_matrix(design):
    assert np.allclose(design.sigma1_chol @ design.sigma1_chol.T, design.sigma1)
    assert design.sigma1[0, 3] == pytest.approx(0.5**3)


@pytest.mark.parametrize("r2", [0.05, 0.50])
def test_tau_gives_the_target_population_r2(design, r2):
    tau = simulate_dgp.signal_strength_tau(r2, design)
    signal = tau * design.sigma_x2 * simulate_dgp.SIGMA_BETA2
    assert signal / (signal + simulate_dgp.SIGMA_EPS2) == pytest.approx(r2, abs=1e-12)


@pytest.mark.parametrize("bad_r2", [0.0, 1.0, -0.1, 1.5])
def test_tau_rejects_r2_outside_zero_one(design, bad_r2):
    with pytest.raises(ValueError):
        simulate_dgp.signal_strength_tau(bad_r2, design)


@pytest.mark.parametrize("r2, q", PANELS)
def test_average_sample_matches_the_targets_r2_sigma_beta_and_q(design, r2, q):
    tau = simulate_dgp.signal_strength_tau(r2, design)
    shares, norms_over_tau, realized_r2, noise_variances = [], [], [], []
    for replication in range(N_REPLICATIONS):
        seed = simulate_dgp.replication_seed(TEST_SEED, 0, replication)
        sample = simulate_dgp.simulate_sample(design, tau, q, seed)
        signal = np.sum((sample.X @ sample.beta0) ** 2)
        noise = np.sum((sample.y - sample.X @ sample.beta0) ** 2)
        noise_variances.append(noise / design.n_obs)
        shares.append(np.mean(sample.beta0 != 0))
        norms_over_tau.append(np.sum(sample.beta0**2) / tau)
        realized_r2.append(signal / (signal + noise))
    assert np.mean(shares) == pytest.approx(q, abs=NONZERO_SHARE_TOL)
    assert np.mean(norms_over_tau) == pytest.approx(
        BETA_NORM_OVER_TAU_TARGET, abs=BETA_NORM_OVER_TAU_TOL
    )
    assert np.mean(realized_r2) == pytest.approx(r2, abs=REALIZED_R2_TOL)
    # The paper samples the error term from N(0, 1): unit variance.
    assert np.mean(noise_variances) == pytest.approx(
        NOISE_VARIANCE_TARGET, abs=NOISE_VARIANCE_TOL
    )


def test_same_seed_gives_identical_samples_and_designs():
    first_design = simulate_dgp.make_fixed_design(TEST_SEED)
    second_design = simulate_dgp.make_fixed_design(TEST_SEED)
    assert np.array_equal(first_design.sigma2, second_design.sigma2)
    tau = simulate_dgp.signal_strength_tau(0.05, first_design)
    seed = simulate_dgp.replication_seed(TEST_SEED, 1, 7)
    one = simulate_dgp.simulate_sample(first_design, tau, 0.2, seed)
    two = simulate_dgp.simulate_sample(second_design, tau, 0.2, seed)
    assert np.array_equal(one.X, two.X) and np.array_equal(one.y, two.y)


def test_a_replication_does_not_depend_on_which_others_ran_before(design):
    """Seeds depend only on (panel, replication), so the result is the same for
    any number of parallel workers and any order of execution."""
    tau = simulate_dgp.signal_strength_tau(0.05, design)

    def draw(panel, replication):
        seed = simulate_dgp.replication_seed(TEST_SEED, panel, replication)
        return simulate_dgp.simulate_sample(design, tau, 0.2, seed)

    alone = draw(panel=2, replication=7)
    for replication in [3, 8, 1]:  # run other replications in between
        draw(panel=2, replication=replication)
    after_others = draw(panel=2, replication=7)
    assert np.array_equal(alone.y, after_others.y)
    # ...and different (panel, replication) keys give different data.
    assert not np.array_equal(alone.y, draw(panel=2, replication=8).y)
    assert not np.array_equal(alone.y, draw(panel=3, replication=7).y)


def test_relative_error_is_zero_for_the_zero_predictor_and_negative_at_beta0(design):
    tau = simulate_dgp.signal_strength_tau(0.05, design)
    seed = simulate_dgp.replication_seed(TEST_SEED, 0, 0)
    sample = simulate_dgp.simulate_sample(design, tau, 0.2, seed)
    zeros = np.zeros(design.n_features)
    assert simulate_dgp.relative_error(zeros, design, tau, sample.beta0) == 0.0
    assert simulate_dgp.relative_error(sample.beta0, design, tau, sample.beta0) < 0


def test_relative_error_matches_the_two_forms_of_equation_8(design):
    """Equation 8 written as a difference of squared norms gives the same number
    as the expanded form used in the code."""
    tau = simulate_dgp.signal_strength_tau(0.05, design)
    seed = simulate_dgp.replication_seed(TEST_SEED, 0, 1)
    sample = simulate_dgp.simulate_sample(design, tau, 0.2, seed)
    beta_hat = 0.5 * sample.beta0 + 0.01
    root = design.sigma2_sqrt
    norm_form = (
        design.n_features
        / (design.n_obs * tau**2)
        * (
            np.sum((root @ (beta_hat - sample.beta0)) ** 2)
            - np.sum((root @ sample.beta0) ** 2)
        )
    )
    assert simulate_dgp.relative_error(beta_hat, design, tau, sample.beta0) == (
        pytest.approx(norm_form, rel=1e-8)
    )
