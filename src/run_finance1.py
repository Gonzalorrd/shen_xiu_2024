"""Run the Finance 1 replication: the Finance 1 row of Table 2 (Shen & Xiu, 2024).

Every model is run through the expanding-window engine on both panels, for the
paper's sample (forecasts 1965-2021, training from 1948; Appendix B.3). Each
stochastic model is repeated under ``N_SEEDS`` seeds, which change the CV folds,
the tree randomness and the SGD order (Appendix B.6(2)); OLS has no randomness
and runs once.

Outputs (in OUTPUT_DIR):

- ``finance1_r2oos.csv``: one row per panel, model and seed, with R2oos in
  percent, for the main target ``build_predictors.TARGET``. This is the file
  the pre-registered tests in ``test_finance1.py`` read.
- ``finance1_forecasts.parquet``: every forecast behind it (y, y_hat, the
  prevailing-mean benchmark, the chosen lambda), for Table B1 and Figure B1.
- ``finance1_r2oos_robustness.csv``: the same with a ``target`` column, for the
  other three premium definitions (simple or log premium, each with Goyal's
  or the compounded risk-free rate; team plan, Section 2.3, item 3). These are
  robustness rows, so they use ``ROBUSTNESS_N_SEEDS`` seeds.

The run takes hours, mostly for the random forest. Work is split into one job
per (model, seed) and spread over the CPU cores; results do not depend on the
number of workers. Finished (panel, target, model) blocks are saved under
``OUTPUT_DIR/finance1_runs/``, and ``--resume`` reuses them after an
interruption (only use it if the code has not changed since).

Usage::

    python src/run_finance1.py                      # full run (what doit runs)
    python src/run_finance1.py --models OLS NN_l2 --n-seeds 3 --skip-robustness
"""

import argparse
import time
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

import build_predictors as bp
import expanding_window as ew
import models
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))

## The paper's Finance 1 design (Appendix B.3). The replication sample is fixed
## at the paper's; the update to the latest year is a separate step (Table C2).
FIRST_TRAIN = "1948"
FORECAST_START = "1965"
REPLICATION_END = "2021"

N_SEEDS = 50
ROBUSTNESS_N_SEEDS = 5
## The four equity premia (simple or log; Goyal's or compounded rf); the main
## target is one of them, the other three are robustness rows.
PREMIA = ["eq_prem", "eq_prem_log", "eq_prem_rfcomp", "eq_prem_log_rfcomp"]
ROBUSTNESS_TARGETS = [t for t in PREMIA if t != bp.TARGET]

RESULTS_FILE = "finance1_r2oos.csv"
FORECASTS_FILE = "finance1_forecasts.parquet"
ROBUSTNESS_FILE = "finance1_r2oos_robustness.csv"
CHECKPOINT_DIR = "finance1_runs"


## Ridge and Lasso join when penalized.py is merged (team plan, Section 3).
def make_model(name, seed):
    """A fresh, unfitted model; ``seed`` sets all of its randomness."""
    factories = {
        "OLS": lambda: models.MinNormOLS(),
        "RF": lambda: models.SubbaggedForest(
            seed, n_jobs=1
        ),  # parallel over seeds instead
        "GBRT": lambda: models.TunedGBRT(seed),
        "NN_l2": lambda: models.PenalizedNet("l2", seed),
        "NN_l1": lambda: models.PenalizedNet("l1", seed),
    }
    return factories[name]()


MODELS = ["OLS", "RF", "GBRT", "NN_l2", "NN_l1"]
DETERMINISTIC_MODELS = {"OLS"}


def seeds_for(model, n_seeds):
    """Seeds 0..n_seeds-1 for a stochastic model; a single seed 0 for OLS."""
    return [0] if model in DETERMINISTIC_MODELS else list(range(n_seeds))


def run_one(panel_data, panel, target, model, seed, end=REPLICATION_END):
    """Forecasts of one model under one seed, labelled for stacking."""
    out = ew.run(
        panel_data,
        make_model(model, seed),
        FORECAST_START,
        target=target,
        predictors=bp.FINANCE1_PREDICTORS,
        first_train=FIRST_TRAIN,
        end=end,
    )
    out = out.reset_index()
    out.insert(0, "seed", seed)
    out.insert(0, "model", model)
    out.insert(0, "target", target)
    out.insert(0, "panel", panel)
    return out


def r2oos_table(forecasts):
    """One R2oos (percent) per panel, target, model and seed."""
    keys = ["panel", "target", "model", "seed"]
    table = forecasts.groupby(keys, sort=False).apply(ew.r2oos, include_groups=False)
    return table.rename("r2oos").reset_index()


def run_block(
    panel_data, panel, target, model, n_seeds, n_jobs, checkpoint_dir, resume
):
    """All seeds of one (panel, target, model), from the checkpoint if --resume."""
    path = checkpoint_dir / f"{panel}_{target}_{model}_{n_seeds}seeds.parquet"
    if resume and path.exists():
        print(f"  {panel} {target} {model}: reused {path.name}")
        return pd.read_parquet(path)
    started = time.perf_counter()
    pieces = Parallel(n_jobs=n_jobs)(
        delayed(run_one)(panel_data, panel, target, model, seed)
        for seed in seeds_for(model, n_seeds)
    )
    block = pd.concat(pieces, ignore_index=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    block.to_parquet(path)
    minutes = (time.perf_counter() - started) / 60
    print(f"  {panel} {target} {model}: {minutes:.1f} min")
    return block


def run_all(
    panels, targets, model_names, n_seeds, n_jobs, output_dir, resume, data_dir=DATA_DIR
):
    """Every block for the given panels, targets and models, stacked."""
    blocks = []
    for panel in panels:
        panel_data = bp.load_finance1_panel(panel, data_dir)
        for target in targets:
            for model in model_names:
                blocks.append(
                    run_block(
                        panel_data, panel, target, model, n_seeds, n_jobs,
                        output_dir / CHECKPOINT_DIR, resume,
                    )
                )  # fmt: skip
    return pd.concat(blocks, ignore_index=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--panels", nargs="+", default=list(bp.PANELS), choices=bp.PANELS
    )
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    parser.add_argument("--robustness-n-seeds", type=int, default=ROBUSTNESS_N_SEEDS)
    parser.add_argument("--skip-robustness", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--resume", action="store_true")
    # settings.config() reads ALL-CAPS options such as --OUTPUT_DIR; leave them to it.
    args, _ = parser.parse_known_args(argv)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Main target {bp.TARGET}: panels {args.panels}, {args.n_seeds} seeds")
    main_run = run_all(
        args.panels, [bp.TARGET], args.models, args.n_seeds, args.n_jobs,
        OUTPUT_DIR, args.resume, DATA_DIR,
    )  # fmt: skip
    main_run.drop(columns="target").to_parquet(OUTPUT_DIR / FORECASTS_FILE)
    results = r2oos_table(main_run).drop(columns="target")
    results.to_csv(OUTPUT_DIR / RESULTS_FILE, index=False)
    print(results.groupby(["panel", "model"], sort=False)["r2oos"].median().round(2))

    if not args.skip_robustness:
        print(
            f"Robustness targets {ROBUSTNESS_TARGETS}: {args.robustness_n_seeds} seeds"
        )
        robustness = run_all(
            args.panels, ROBUSTNESS_TARGETS, args.models, args.robustness_n_seeds,
            args.n_jobs, OUTPUT_DIR, args.resume, DATA_DIR,
        )  # fmt: skip
        r2oos_table(robustness).to_csv(OUTPUT_DIR / ROBUSTNESS_FILE, index=False)


if __name__ == "__main__":
    main()
