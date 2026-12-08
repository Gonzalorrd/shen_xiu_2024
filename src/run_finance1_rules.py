"""Diagnostics behind the two Finance 1 rules fixed before seeing their results.

Both rules were fixed on 2026-12-05, before any of these diagnostics existed.
Appendix C of the report states their outcomes, whatever they are.

- Rule 3, trees in the forest's cross-validation. On Panel G with seeds
  0..RF_SEEDS-1, the forest scores each CV candidate with ``models.RF_CV_TREES``
  trees (the main specification) and with ``models.RF_N_TREES`` trees. If the two
  medians of R2oos differed by more than the forest's tolerance, the second
  number would become the main specification.
- Rule 4, the networks' lambda grid. Table B2's range, log(lambda) in [-2, 1],
  is always the main specification. With seeds 0..WIDE_SEEDS-1 on both panels,
  the CV choices of both networks are recorded on a wider grid,
  ``WIDE_LOG_LAMBDAS``. Suppose that, on either panel, at least ``SHARE_BELOW``
  of a network's choices fall below Table B2's range. That network then gets a
  robustness run under ``run_finance1.N_SEEDS`` seeds. Its grid has Table B2's
  width and number of points, moved in steps of ``GRID_STEP`` so that its
  centre is the median choice.

Outputs, committed under MANUAL_DATA_DIR (see ``finance1_files.py``), which
finance1_numbers.py reads:

- ``finance1_rf_cv_trees.csv``: panel, model, cv_trees, seed, r2oos.
- ``finance1_nn_wide_grid.csv``: panel, model, seed, n_train, log_lambda, one
  CV choice per forecast window.
- ``finance1_nn_centred.csv``: panel, model, seed, r2oos, the grid (grid_low,
  grid_high, grid_points) and the share of windows at each of its edges
  (at_low_edge, at_high_edge), for every network that rule 4 selects.

All three hold R2oos and lambda choices only, no forecasts, so they are safe to
commit although rule 4 also runs on Panel R.

Slow: about 50 minutes on an 8-core, 16-thread machine, almost all of it the
forest scored with 500 trees. The forest and the wider grid share one queue of
jobs, slowest first; the robustness runs follow, because rule 4 picks them from
the wider grid's choices. Results do not depend on the number of workers.

The results are committed, so doit does not rerun this script on its own:
``doit -a run_finance1_rules`` does. It runs both panels together, because rule
4 pools their choices (it was fixed that way before its results), so it needs
Panel R and therefore the WRDS pulls.

Usage::

    python src/run_finance1_rules.py
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import build_predictors as bp
import expanding_window as ew
import finance1_files as files
import models
import run_finance1 as rf
from settings import config

DATA_DIR = Path(config("DATA_DIR"))

## Rule 3.
RF_PANEL = "G"
RF_SEEDS = 10
RF_CV_TREES = (models.RF_N_TREES, models.RF_CV_TREES)  # slowest first

## Rule 4.
WIDE_SEEDS = 20
WIDE_LOG_LAMBDAS = tuple(float(v) for v in np.arange(-5.0, 2.0001, 0.5))
SHARE_BELOW = 0.10
GRID_STEP = 0.5
NETWORKS = {"NN_l2": ("l2", models.NN_L2_GRID), "NN_l1": ("l1", models.NN_L1_GRID)}


def _forecasts(panel_data, model):
    """The model's expanding-window forecasts over the paper's sample."""
    return ew.run(
        panel_data,
        model,
        rf.FORECAST_START,
        target=bp.FINANCE1_TARGET,
        predictors=bp.FINANCE1_PREDICTORS,
        first_train=rf.FIRST_TRAIN,
        end=rf.REPLICATION_END,
    )


def _network(name, seed, log_lambdas):
    """One of the two networks, with Table B2's other settings and these lambdas."""
    penalty, grid = NETWORKS[name]
    return models.PenalizedNet(penalty, seed, grid={**grid, "log_lambda": log_lambdas})


def forest_run(panel_data, panel, cv_trees, seed):
    """Rule 3: the forest's R2oos when each CV candidate is scored with ``cv_trees`` trees."""
    forest = models.SubbaggedForest(seed, cv_trees=cv_trees, n_jobs=1)
    r2 = ew.r2oos(_forecasts(panel_data, forest))
    return {
        "panel": panel,
        "model": "RF",
        "cv_trees": cv_trees,
        "seed": seed,
        "r2oos": r2,
    }


def wide_grid_run(panel_data, panel, network, seed):
    """Rule 4: the network's CV choice of log(lambda) in each window, on the wider grid."""
    out = _forecasts(panel_data, _network(network, seed, WIDE_LOG_LAMBDAS))
    return pd.DataFrame(
        {
            "panel": panel,
            "model": network,
            "seed": seed,
            "n_train": out["n_train"].to_numpy(),
            "log_lambda": np.log(out["lambda_"].to_numpy()).round(2),
        }
    )


def centred_run(panel_data, panel, network, seed, log_lambdas):
    """Rule 4's robustness run: R2oos on the centred grid, and how often it binds."""
    out = _forecasts(panel_data, _network(network, seed, log_lambdas))
    chosen = np.log(out["lambda_"].to_numpy())
    return {
        "panel": panel,
        "model": network,
        "seed": seed,
        "r2oos": ew.r2oos(out),
        "grid_low": log_lambdas[0],
        "grid_high": log_lambdas[-1],
        "grid_points": len(log_lambdas),
        "at_low_edge": float(np.isclose(chosen, log_lambdas[0]).mean()),
        "at_high_edge": float(np.isclose(chosen, log_lambdas[-1]).mean()),
    }


def share_below(choices, low=models.NN_LOG_LAMBDAS[0]):
    """Share of the CV choices below Table B2's range, per (model, panel)."""
    return choices.groupby(["model", "panel"])["log_lambda"].apply(
        lambda x: (x < low).mean()
    )


def needs_robustness(shares, network):
    """Rule 4: at least SHARE_BELOW of the network's choices below the range, on either panel."""
    return any(
        share >= SHARE_BELOW for (model, _), share in shares.items() if model == network
    )


def centred_grid(choices, base=models.NN_LOG_LAMBDAS, step=GRID_STEP):
    """Table B2's grid, moved in steps of ``step`` so that its centre is the median choice.

    The rule does not say which way to move when the median falls between two
    steps, so that case raises instead of choosing.
    """
    centre = (base[0] + base[-1]) / 2
    steps = (float(np.median(choices)) - centre) / step
    if not math.isclose(steps, round(steps)):
        raise ValueError(
            f"The median choice, {np.median(choices)}, falls between two steps of "
            f"{step} from the centre of Table B2's grid ({centre})."
        )
    shift = step * round(steps)
    moved = np.linspace(base[0] + shift, base[-1] + shift, len(base))
    return tuple(float(v) for v in moved)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-jobs", type=int, default=-1)
    # settings.config() reads ALL-CAPS options such as --MANUAL_DATA_DIR; leave them to it.
    args, _ = parser.parse_known_args(argv)
    files.MANUAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    panels = {panel: bp.load_finance1_panel(panel, DATA_DIR) for panel in bp.PANELS}
    started = time.perf_counter()

    ## The forest (rule 3) and the wider grid (rule 4) share one queue.
    forest_jobs = [
        delayed(forest_run)(panels[RF_PANEL], RF_PANEL, trees, seed)
        for trees in RF_CV_TREES
        for seed in range(RF_SEEDS)
    ]
    wide_jobs = [
        delayed(wide_grid_run)(panels[panel], panel, network, seed)
        for panel in bp.PANELS
        for network in NETWORKS
        for seed in range(WIDE_SEEDS)
    ]
    done = Parallel(n_jobs=args.n_jobs)(forest_jobs + wide_jobs)
    forest = pd.DataFrame(done[: len(forest_jobs)]).sort_values(["cv_trees", "seed"])
    forest.to_csv(files.rf_cv_trees(), index=False)
    wide = pd.concat(done[len(forest_jobs) :], ignore_index=True)
    wide.to_csv(files.nn_wide_grid(), index=False)
    print(
        f"Forest and wider grid done after {(time.perf_counter() - started) / 60:.1f} min"
    )
    print(forest.groupby("cv_trees")["r2oos"].median().round(2))

    ## Rule 4's robustness runs, for the networks it selects.
    shares = share_below(wide)
    print("Share of choices below Table B2's range:")
    print(shares.round(3))
    grids = {
        network: centred_grid(wide.loc[wide["model"] == network, "log_lambda"])
        for network in NETWORKS
        if needs_robustness(shares, network)
    }
    centred_jobs = [
        delayed(centred_run)(panels[panel], panel, network, seed, grid)
        for network, grid in grids.items()
        for panel in bp.PANELS
        for seed in range(rf.N_SEEDS)
    ]
    centred = pd.DataFrame(
        Parallel(n_jobs=args.n_jobs)(centred_jobs),
        columns=[
            "panel", "model", "seed", "r2oos", "grid_low", "grid_high",
            "grid_points", "at_low_edge", "at_high_edge",
        ],
    )  # fmt: skip
    centred.to_csv(files.nn_centred(), index=False)
    for network, grid in grids.items():
        medians = centred[centred["model"] == network].groupby("panel")["r2oos"]
        print(f"{network} on {grid}: median R2oos")
        print(medians.median().round(2))
    print(f"All done after {(time.perf_counter() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
