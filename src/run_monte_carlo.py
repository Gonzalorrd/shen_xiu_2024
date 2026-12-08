"""Monte Carlo for Figure 5 / Table 1 of Shen & Xiu (2024): Ridge vs Lasso, weak signals.

For each of three panels (R^2, q) = (5%, 0.2), (5%, 0.8), (50%, 0.2) it runs 1,000
replications. One replication (Algorithm 1 of Appendix A):
  1. draws a sample from the DGP in ``simulate_dgp``;
  2. draws ONE 10-fold partition, shared by Ridge and Lasso (paired comparison);
  3. fits Ridge and Lasso by cross-validation (``penalized.fit_cv``);
  4. records the relative error Delta against the zero predictor (equation 8),
     the chosen lambda, the number of non-zero coefficients, and whether CV picked
     the first (largest) lambda on the path.

Reproducibility: every replication takes its seeds from keys (panel, replication)
of one master seed (``settings.MC_SEED``), so the output does not depend on how many
worker processes run or in what order. The raw draws are saved to a parquet file
and the figure and table are rebuilt from it without re-simulating.

Run from the project root:
    python src/run_monte_carlo.py                       # full run, saves to data_manual/ (committed)
    python src/run_monte_carlo.py --n-replications 20 --n-jobs 2 --output small.parquet
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import penalized
import simulate_dgp
from settings import MC_PYTHON_DRAWS, MC_SEED

OUTPUT_PATH = MC_PYTHON_DRAWS

N_REPLICATIONS = 1000
N_FOLDS = 10
# (R^2, q) in the order of Figure 5 / Table 1; the position is the panel index.
PANELS = [(0.05, 0.2), (0.05, 0.8), (0.50, 0.2)]
METHODS = ("ridge", "lasso")
# Seeds of the folds use a different key prefix than the data (simulate_dgp uses 1),
# so drawing folds never consumes random numbers that belong to the data.
FOLD_KEY_PREFIX = 2
# Leave two cores free so the machine stays usable during the run.
DEFAULT_N_JOBS = max(1, (os.cpu_count() or 2) - 2)
PROGRESS_EVERY = 250

COLUMNS = [
    "r2",
    "q",
    "method",
    "replication",
    "delta",
    "selected_first_lambda",
    "lambda_hat",
    "n_nonzero",
    # The seed the draws came from: a test compares it with settings.MC_SEED, so draws
    # left over from another seed fail run_pytest instead of reaching the report.
    "master_seed",
]


@lru_cache(maxsize=4)
def fixed_design_for(master_seed, n_obs, n_features):
    """Build the fixed design once per process (cheap, and avoids pickling it)."""
    return simulate_dgp.make_fixed_design(master_seed, n_obs, n_features)


def fold_seed(master_seed, panel_index, replication):
    """Seed of the fold partition of one replication, separate from the data seed."""
    return np.random.SeedSequence(
        master_seed, spawn_key=(FOLD_KEY_PREFIX, panel_index, replication)
    )


def replication_folds(n_obs, master_seed, panel_index, replication):
    """The one 10-fold partition shared by Ridge and Lasso in a replication."""
    seed = fold_seed(master_seed, panel_index, replication)
    return penalized.make_folds(n_obs, "random", N_FOLDS, seed=seed)


def run_replication(task, master_seed, n_obs, n_features):
    """Run one (panel, replication) and return one row per method."""
    panel_index, replication = task
    r2, q = PANELS[panel_index]
    design = fixed_design_for(master_seed, n_obs, n_features)
    tau = simulate_dgp.signal_strength_tau(r2, design)
    sample = simulate_dgp.simulate_sample(
        design,
        tau,
        q,
        simulate_dgp.replication_seed(master_seed, panel_index, replication),
    )
    folds = replication_folds(n_obs, master_seed, panel_index, replication)

    rows = []
    for method in METHODS:
        fit = penalized.fit_cv(sample.X, sample.y, method, folds=folds)
        rows.append(
            {
                "r2": r2,
                "q": q,
                "method": method,
                "replication": replication,
                "delta": simulate_dgp.relative_error(
                    fit.coef, design, tau, sample.beta0
                ),
                "selected_first_lambda": fit.selected_first_lambda,
                "lambda_hat": fit.lambda_hat,
                "n_nonzero": fit.n_nonzero,
                "master_seed": master_seed,
            }
        )
    return rows


def assemble_draws(rows):
    """Turn rows (dicts with the columns in ``COLUMNS``) into a DataFrame sorted by
    panel, replication and method, so the output never depends on execution order."""
    method_order = {method: i for i, method in enumerate(METHODS)}
    panel_order = {panel: i for i, panel in enumerate(PANELS)}
    draws = pd.DataFrame(rows, columns=COLUMNS)
    draws["_sort"] = [
        (panel_order[(r2, q)], replication, method_order[method])
        for r2, q, replication, method in zip(
            draws["r2"], draws["q"], draws["replication"], draws["method"]
        )
    ]
    return draws.sort_values("_sort").drop(columns="_sort").reset_index(drop=True)


def _limit_blas_threads():
    """In each worker, use one BLAS thread so processes do not fight for cores."""
    global _THREAD_LIMITS
    _THREAD_LIMITS = threadpool_limits(limits=1)


def run_monte_carlo(
    n_replications=N_REPLICATIONS,
    n_jobs=DEFAULT_N_JOBS,
    n_obs=simulate_dgp.N_OBS,
    n_features=simulate_dgp.N_FEATURES,
    master_seed=MC_SEED,
    output_path=OUTPUT_PATH,
    verbose=True,
):
    """Run every replication of every panel, save the raw draws, return them.

    Returns a DataFrame with the columns in ``COLUMNS`` (one row per panel,
    replication and method), sorted by panel, replication and method.
    """
    tasks = [
        (panel_index, replication)
        for panel_index in range(len(PANELS))
        for replication in range(n_replications)
    ]
    work = partial(
        run_replication, master_seed=master_seed, n_obs=n_obs, n_features=n_features
    )

    started = time.time()
    rows = []
    if n_jobs == 1:
        results = map(work, tasks)
        pool = None
    else:
        pool = ProcessPoolExecutor(max_workers=n_jobs, initializer=_limit_blas_threads)
        results = pool.map(work, tasks, chunksize=1)
    try:
        for done, replication_rows in enumerate(results, start=1):
            rows.extend(replication_rows)
            if verbose and done % PROGRESS_EVERY == 0:
                print(f"  {done}/{len(tasks)} replications, {time.time() - started:.0f}s", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()

    draws = assemble_draws(rows)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        draws.to_parquet(output_path, index=False)
        if verbose:
            print(f"Saved {len(draws)} rows to {output_path} in {time.time() - started:.0f}s", flush=True)
    return draws


def main():
    """Command-line entry point."""
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n-replications", type=int, default=N_REPLICATIONS)
    parser.add_argument("--n-jobs", type=int, default=DEFAULT_N_JOBS)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    run_monte_carlo(
        n_replications=args.n_replications,
        n_jobs=args.n_jobs,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
