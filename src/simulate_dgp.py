"""Data-generating process of Figure 5 (Shen & Xiu 2024, Section 3.1) and its error metric.

Each Monte Carlo sample is

    y = X beta0 + eps,   X = Sigma1^(1/2) Z Sigma2^(1/2),   eps = Sigma_eps^(1/2) z

with Z (n x p) and z (n) filled with independent N(0, 1) draws, n = 500, p = 300.

Fixed once and shared by every sample and every panel (``make_fixed_design``):
    Sigma1   AR(1) across rows, (Sigma1)_ij = rho^|i-j| with rho = 0.5
    Sigma2   Q diag(l) Q', l ~ U(0.5, 1.5), Q a Haar-random orthogonal matrix
    Sigma_eps  diagonal, entries ~ U(0.5, 1.5)

Drawn in every sample (``simulate_sample``):
    beta0 = sqrt(tau / p) * b0, with b0_j iid (1 - q) delta_0 + q N(0, sigma_beta^2 / q)
    where tau is calibrated so the population R^2 hits its target.

Seeding: every random object comes from ``numpy.random.SeedSequence`` keyed by a
single master seed. The fixed matrices use key (0,); sample (panel, replication)
uses key (1, panel, replication). A sample therefore depends only on its own key,
never on how many workers run or in which order, so results are reproducible.
"""

from dataclasses import dataclass

import numpy as np

N_OBS = 500
N_FEATURES = 300
RHO = 0.5
SIGMA_BETA2 = 1.0  # variance of the non-zero entries of b0 before scaling by 1/q
LOWER_BOUND_UNIFORM = 0.5
UPPER_BOUND_UNIFORM = 1.5

FIXED_DESIGN_KEY = (0,)
REPLICATION_KEY_PREFIX = 1


@dataclass
class FixedDesign:
    """Objects drawn once and held fixed across all samples and panels.

    sigma1:       (n, n) AR(1) covariance across rows
    sigma1_chol:  (n, n) lower Cholesky factor of sigma1 (gives Sigma1^(1/2) Z)
    sigma2:       (p, p) cross-sectional covariance of the predictors
    sigma2_sqrt:  (p, p) symmetric square root of sigma2
    eps_scale:    (n,) square roots of the diagonal of Sigma_eps
    sigma_x2:     Tr(Sigma2) / p, the realized average predictor variance
    sigma_eps2:   Tr(Sigma_eps) / n, the realized average noise variance
    """

    n_obs: int
    n_features: int
    rho: float
    sigma1: np.ndarray
    sigma1_chol: np.ndarray
    sigma2: np.ndarray
    sigma2_sqrt: np.ndarray
    eps_scale: np.ndarray
    sigma_x2: float
    sigma_eps2: float


@dataclass
class Sample:
    """One simulated data set: predictors, outcome, and the true coefficients."""

    X: np.ndarray
    y: np.ndarray
    beta0: np.ndarray


def haar_orthogonal_matrix(n_dim, rng):
    """Random orthogonal matrix from the Haar distribution.

    QR of a Gaussian matrix gives an orthogonal Q, but only multiplying each
    column by the sign of the matching diagonal entry of R makes it uniform.
    """
    gaussian = rng.standard_normal((n_dim, n_dim))
    q_matrix, r_matrix = np.linalg.qr(gaussian)
    return q_matrix * np.sign(np.diag(r_matrix))


def make_fixed_design(master_seed, n_obs=N_OBS, n_features=N_FEATURES, rho=RHO):
    """Draw Sigma1, Sigma2 and Sigma_eps once from the master seed."""
    rng = np.random.default_rng(
        np.random.SeedSequence(master_seed, spawn_key=FIXED_DESIGN_KEY)
    )
    eigenvalues = rng.uniform(LOWER_BOUND_UNIFORM, UPPER_BOUND_UNIFORM, n_features)
    rotation = haar_orthogonal_matrix(n_features, rng)
    eps_variances = rng.uniform(LOWER_BOUND_UNIFORM, UPPER_BOUND_UNIFORM, n_obs)

    sigma2 = (rotation * eigenvalues) @ rotation.T
    sigma2 = (sigma2 + sigma2.T) / 2  # remove floating point asymmetry
    sigma2_sqrt = (rotation * np.sqrt(eigenvalues)) @ rotation.T
    sigma2_sqrt = (sigma2_sqrt + sigma2_sqrt.T) / 2

    rows = np.arange(n_obs)
    sigma1 = rho ** np.abs(rows[:, None] - rows[None, :])
    return FixedDesign(
        n_obs=n_obs,
        n_features=n_features,
        rho=rho,
        sigma1=sigma1,
        sigma1_chol=np.linalg.cholesky(sigma1),
        sigma2=sigma2,
        sigma2_sqrt=sigma2_sqrt,
        eps_scale=np.sqrt(eps_variances),
        sigma_x2=float(np.trace(sigma2) / n_features),
        sigma_eps2=float(eps_variances.mean()),
    )


def signal_strength_tau(r2, design):
    """tau such that R^2 = tau sx2 sb2 / (tau sx2 sb2 + se2) equals ``r2``.

    Uses the realized Tr(Sigma2)/p and Tr(Sigma_eps)/n of the fixed design.
    """
    if not 0 < r2 < 1:
        raise ValueError(f"r2 must be strictly between 0 and 1, got {r2}")
    return r2 / (1 - r2) * design.sigma_eps2 / (design.sigma_x2 * SIGMA_BETA2)


def replication_seed(master_seed, panel_index, replication):
    """Seed for one (panel, replication); independent of execution order."""
    return np.random.SeedSequence(
        master_seed, spawn_key=(REPLICATION_KEY_PREFIX, panel_index, replication)
    )


def simulate_sample(design, tau, q, seed):
    """Draw one sample (X, y, beta0) for signal strength tau and sparsity q.

    ``q`` is the share of non-zero coefficients; ``seed`` comes from
    ``replication_seed``.
    """
    if not 0 < q <= 1:
        raise ValueError(f"q must be in (0, 1], got {q}")
    rng = np.random.default_rng(seed)
    n_obs, n_features = design.n_obs, design.n_features
    Z = rng.standard_normal((n_obs, n_features))
    z = rng.standard_normal(n_obs)
    is_nonzero = rng.random(n_features) < q
    slab = rng.standard_normal(n_features) * np.sqrt(SIGMA_BETA2 / q)

    beta0 = np.sqrt(tau / n_features) * np.where(is_nonzero, slab, 0.0)
    X = design.sigma1_chol @ Z @ design.sigma2_sqrt
    y = X @ beta0 + design.eps_scale * z
    return Sample(X=X, y=y, beta0=beta0)


def relative_error(beta_hat, design, tau, beta0):
    """Equation 8: error of ``beta_hat`` relative to the zero predictor.

    Delta = p / (n tau^2) * (b' Sigma2 b - 2 b' Sigma2 beta0). Negative means the
    estimator beats predicting zero; exactly 0 is the zero predictor itself. It
    uses the true beta0 and Sigma2, so no out-of-sample draw is needed.
    """
    sigma2 = design.sigma2
    quadratic = beta_hat @ sigma2 @ beta_hat
    cross = beta_hat @ sigma2 @ beta0
    scale = design.n_features / (design.n_obs * tau**2)
    return float(scale * (quadratic - 2 * cross))
