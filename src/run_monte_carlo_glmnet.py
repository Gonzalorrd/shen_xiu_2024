"""Monte Carlo of Figure 5 / Table 1 with the real glmnet (R), the package the paper used.

Why this exists. The paper used glmnet, so Table 1 is replicated with glmnet itself, and
this run decides the verdict. ``run_monte_carlo.py`` repeats the experiment with our Python
``penalized.py``, on the same data and folds, as a cross-check. The two runs agree draw by
draw because ``penalized.fit_cv`` follows the fold procedure of ``cv.glmnet``: every fold
has its own lambda path, with the null model at Ridge's first lambda, read at the
full-sample lambdas by interpolation. An earlier version fitted each fold exactly at the
full-sample grid and picked the first lambda much more often than glmnet.

Division of labour: Python draws everything random (data from ``simulate_dgp`` and the
same fold partition as ``run_monte_carlo.py``, from the same seeds) and computes Delta;
R (``glmnet_cv.R``) only runs ``cv.glmnet`` on the folds Python gives it. Output has the
same columns as ``run_monte_carlo.py``.

This step needs R with the glmnet package, which is optional for the rest of the
project. Without them it fails with a clear message and its tests are skipped.

Run from the project root:
    python src/run_monte_carlo_glmnet.py
    python src/run_monte_carlo_glmnet.py --n-replications 20 --n-jobs 2 --output small.parquet
"""

import argparse
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

import run_monte_carlo as rmc
import simulate_dgp
from settings import MC_SEED, config

DATA_DIR = config("DATA_DIR")
OUTPUT_PATH = DATA_DIR / "monte_carlo_deltas_glmnet.parquet"
R_SCRIPT = Path(__file__).with_name("glmnet_cv.R")
# Replications per R call: amortizes R's start-up time, keeps temporary files small.
CHUNK_SIZE = 25


def glmnet_available(rscript="Rscript"):
    """True if Rscript exists and the glmnet package loads."""
    if shutil.which(rscript) is None:
        return False
    check = subprocess.run(
        [rscript, "-e", "suppressMessages(library(glmnet))"],
        capture_output=True,
        env=_r_environment(),
    )
    return check.returncode == 0


def _r_environment():
    """Environment for R: one BLAS thread per R process (we parallelize in Python)."""
    return {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def _write_replication(directory, index, sample, folds):
    """Write X (row-major), y and the fold ids (1..K) of one replication for R."""
    foldid = np.zeros(len(sample.y), dtype="<i4")
    for k, (_, validation) in enumerate(folds, start=1):
        foldid[validation] = k
    sample.X.astype("<f8").tofile(directory / f"X_{index}.bin")
    sample.y.astype("<f8").tofile(directory / f"y_{index}.bin")
    foldid.tofile(directory / f"fold_{index}.bin")


def run_chunk(tasks, master_seed, n_obs, n_features, rscript):
    """Run a list of (panel, replication) tasks: Python data, R cross-validation."""
    design = rmc.fixed_design_for(master_seed, n_obs, n_features)
    samples = []
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for index, (panel_index, replication) in enumerate(tasks):
            r2, q = rmc.PANELS[panel_index]
            tau = simulate_dgp.signal_strength_tau(r2, design)
            sample = simulate_dgp.simulate_sample(
                design,
                tau,
                q,
                simulate_dgp.replication_seed(master_seed, panel_index, replication),
            )
            folds = rmc.replication_folds(n_obs, master_seed, panel_index, replication)
            _write_replication(directory, index, sample, folds)
            samples.append((r2, q, tau, sample))

        result = subprocess.run(
            [rscript, str(R_SCRIPT), str(directory), str(n_obs), str(n_features), str(len(tasks))],
            capture_output=True,
            text=True,
            env=_r_environment(),
        )
        if result.returncode != 0:
            raise RuntimeError(f"glmnet_cv.R failed:\n{result.stderr[-2000:]}")

        summary = pd.read_csv(directory / "summary.csv")
        coefs = {
            method: np.fromfile(directory / f"coef_{method}.bin", dtype="<f8").reshape(
                len(tasks), n_features
            )
            for method in rmc.METHODS
        }

    rows = []
    for (index, (panel_index, replication)), (r2, q, tau, sample) in zip(enumerate(tasks), samples):
        for method in rmc.METHODS:
            info = summary[(summary["i"] == index) & (summary["method"] == method)].iloc[0]
            rows.append(
                {
                    "r2": r2,
                    "q": q,
                    "method": method,
                    "replication": replication,
                    "delta": simulate_dgp.relative_error(
                        coefs[method][index], design, tau, sample.beta0
                    ),
                    "selected_first_lambda": bool(info["first"]),
                    "lambda_hat": float(info["lambda_min"]),
                    "n_nonzero": int(info["nnz"]),
                }
            )
    return rows


def run_monte_carlo_glmnet(
    n_replications=rmc.N_REPLICATIONS,
    n_jobs=rmc.DEFAULT_N_JOBS,
    n_obs=simulate_dgp.N_OBS,
    n_features=simulate_dgp.N_FEATURES,
    master_seed=MC_SEED,
    output_path=OUTPUT_PATH,
    chunk_size=CHUNK_SIZE,
    rscript="Rscript",
    verbose=True,
):
    """Run every replication of every panel with glmnet, save and return the draws."""
    if not glmnet_available(rscript):
        raise RuntimeError(
            "This step needs R with the glmnet package (install.packages('glmnet')). "
            "Use run_monte_carlo.py for the pure-Python version."
        )
    tasks = [
        (panel_index, replication)
        for panel_index in range(len(rmc.PANELS))
        for replication in range(n_replications)
    ]
    chunks = [tasks[i : i + chunk_size] for i in range(0, len(tasks), chunk_size)]
    work = partial(
        run_chunk,
        master_seed=master_seed,
        n_obs=n_obs,
        n_features=n_features,
        rscript=rscript,
    )

    started = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, n_jobs)) as pool:
        for done, chunk_rows in enumerate(pool.map(work, chunks), start=1):
            rows.extend(chunk_rows)
            if verbose:
                print(
                    f"  {done}/{len(chunks)} chunks, {time.time() - started:.0f}s",
                    flush=True,
                )
    draws = rmc.assemble_draws(rows)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        draws.to_parquet(output_path, index=False)
        if verbose:
            print(f"Saved {len(draws)} rows to {output_path} in {time.time() - started:.0f}s", flush=True)
    return draws


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n-replications", type=int, default=rmc.N_REPLICATIONS)
    parser.add_argument("--n-jobs", type=int, default=rmc.DEFAULT_N_JOBS)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    run_monte_carlo_glmnet(
        n_replications=args.n_replications, n_jobs=args.n_jobs, output_path=args.output
    )


if __name__ == "__main__":
    main()
