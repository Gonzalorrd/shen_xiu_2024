"""Theory check of Figure 5 that does not depend on cross-validation (Appendix A.6, item 4).

Theorem 2 of Shen & Xiu (2024) says that, for the paper's Ridge with tuning
lambda_n = lambda / tau, the relative error Delta of equation 8 converges in probability to

    alpha*(lambda) = 2 theta2 sigma_x^4 ( sigma_eps^2 theta1 / (2 lambda^2) - sigma_beta^2 / lambda ),

which is smallest at lambda_opt = sigma_eps^2 theta1 / sigma_beta^2, where it equals

    alpha*(lambda_opt) = - theta2 sigma_x^4 sigma_beta^4 / (sigma_eps^2 theta1).

With all the constants equal to one except theta2 = 13/12 this is -13/12. Here the
constants are the REALIZED ones of the fixed design (Assumption 5):

    sigma_x^2 = Tr(Sigma2) / p                    sigma_eps^2 = Tr(Sigma_eps) / n
    theta1 = Tr(Sigma_eps Sigma1) / (n sigma_eps^2)
    theta2 = Tr(Sigma2^2) / (p sigma_x^4)         sigma_beta^2 = simulate_dgp.SIGMA_BETA2

This module fits the paper's own Ridge, not ``penalized.py``: no standardization, no
intercept, objective (1/n)||y - X b||^2 + (p lambda_n / n)||b||^2 (Section 2.5), whose
solution is (X'X + p lambda_n I)^(-1) X'y. It then draws the same samples as the main
Monte Carlo (same keys), fits Ridge at lambda_opt / tau, and summarizes Delta next to
alpha*. At n = 500 this is a diagnostic, not a pass/fail test: no tolerance is set on
where Delta is centered. If it is off, the report says so.

Run from the project root:   python src/alpha_star_diagnostic.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import run_monte_carlo as rmc
import simulate_dgp
from settings import MC_SEED, config

OUTPUT_DIR = config("OUTPUT_DIR")
OUTPUT_PATH = OUTPUT_DIR / "alpha_star_diagnostic.csv"

# The paper's nominal value when every constant but theta2 is one: -theta2 = -13/12.
NOMINAL_ALPHA_STAR = -13 / 12
# Theorem 2 is a statement about weak signals. Panels with R^2 below this (A and B) are
# weak-signal cases; panel C (R^2 = 50%) is the strong-signal control, where alpha* does
# not apply, so its alpha* columns are left empty.
WEAK_SIGNAL_R2_BELOW = 0.5


def design_constants(design):
    """The realized constants of Assumption 5 for a fixed design, as a dict."""
    n_obs, n_features = design.n_obs, design.n_features
    noise_variances = design.eps_scale**2
    sigma_x2 = design.sigma_x2
    sigma_eps2 = design.sigma_eps2
    theta1 = noise_variances @ np.diag(design.sigma1) / (n_obs * sigma_eps2)
    theta2 = np.trace(design.sigma2 @ design.sigma2) / (n_features * sigma_x2**2)
    return {
        "sigma_x2": sigma_x2,
        "sigma_eps2": sigma_eps2,
        "sigma_beta2": simulate_dgp.SIGMA_BETA2,
        "theta1": float(theta1),
        "theta2": float(theta2),
    }


def alpha_star(lam, constants):
    """Theorem 2's limit of Delta for lambda_n = lam / tau (``lam`` may be an array)."""
    c = constants
    lam = np.asarray(lam, dtype=float)
    return (
        2
        * c["theta2"]
        * c["sigma_x2"] ** 2
        * (c["sigma_eps2"] * c["theta1"] / (2 * lam**2) - c["sigma_beta2"] / lam)
    )


def optimal_lambda(constants):
    """lambda_opt = sigma_eps^2 theta1 / sigma_beta^2, the minimizer of alpha_star."""
    c = constants
    return c["sigma_eps2"] * c["theta1"] / c["sigma_beta2"]


def ridge_paper(X, y, lambda_n):
    """The paper's Ridge: argmin (1/n)||y - X b||^2 + (p lambda_n / n)||b||^2."""
    n_features = X.shape[1]
    gram = X.T @ X + n_features * lambda_n * np.eye(n_features)
    return np.linalg.solve(gram, X.T @ y)


def run_diagnostic(
    n_replications=rmc.N_REPLICATIONS,
    n_obs=simulate_dgp.N_OBS,
    n_features=simulate_dgp.N_FEATURES,
    master_seed=MC_SEED,
):
    """Fit the paper's Ridge at lambda_opt / tau on every Monte Carlo sample.

    Returns (draws, constants): ``draws`` has one row per panel and replication with
    the columns r2, q, replication, delta, sorted by panel and replication.
    """
    design = simulate_dgp.make_fixed_design(master_seed, n_obs, n_features)
    constants = design_constants(design)
    lam_opt = optimal_lambda(constants)
    rows = []
    for panel_index, (r2, q) in enumerate(rmc.PANELS):
        tau = simulate_dgp.signal_strength_tau(r2, design)
        for replication in range(n_replications):
            sample = simulate_dgp.simulate_sample(
                design,
                tau,
                q,
                simulate_dgp.replication_seed(master_seed, panel_index, replication),
            )
            beta_hat = ridge_paper(sample.X, sample.y, lam_opt / tau)
            rows.append(
                {
                    "r2": r2,
                    "q": q,
                    "replication": replication,
                    "delta": simulate_dgp.relative_error(
                        beta_hat, design, tau, sample.beta0
                    ),
                }
            )
    return pd.DataFrame(rows), constants


def summarize(draws, constants):
    """One row per panel: quartiles, mean and standard error of the mean of Delta, and alpha* (realized and nominal).

    ``weak_signal`` is True where Theorem 2 applies; the alpha* columns are NaN (empty in
    the CSV) in the other panels, so a gap there is never read as a miss.
    """
    theory = float(alpha_star(optimal_lambda(constants), constants))
    rows = []
    for (r2, q), group in draws.groupby(["r2", "q"], sort=False):
        q1, q2, q3 = np.quantile(group["delta"], [0.25, 0.50, 0.75])
        weak_signal = bool(r2 < WEAK_SIGNAL_R2_BELOW)
        rows.append(
            {
                "r2": r2,
                "q": q,
                "n_draws": len(group),
                "q1": q1,
                "median": q2,
                "q3": q3,
                "mean": group["delta"].mean(),
                "mean_se": group["delta"].std(ddof=1) / np.sqrt(len(group)),
                "weak_signal": weak_signal,
                "alpha_star_realized": theory if weak_signal else np.nan,
                "alpha_star_nominal": NOMINAL_ALPHA_STAR if weak_signal else np.nan,
            }
        )
    return pd.DataFrame(rows)


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n-replications", type=int, default=rmc.N_REPLICATIONS)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    draws, constants = run_diagnostic(n_replications=args.n_replications)
    summary = summarize(draws, constants)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
