"""Run the Finance 1 replication: the Finance 1 row of Table 2 (Shen & Xiu, 2024).

Every model is run through the expanding-window engine on each panel asked for,
for the paper's sample (forecasts 1965-2021, training from 1948; Appendix B.3).
Each stochastic model is repeated under ``N_SEEDS`` seeds, which change the CV
folds, the tree randomness and the SGD order (Appendix B.6(2)); OLS has no
randomness and runs once.

Outputs, one set per panel (``finance1_files.py`` says where each goes):

- ``finance1_r2oos_{panel}.csv`` (committed): one row per model and seed, with
  R2oos in percent, for the Finance 1 target ``build_predictors.FINANCE1_TARGET``
  (GLP's premium, the paper's footnote 16). These are the files the
  pre-registered tests in ``test_finance1.py`` read.
- ``finance1_forecasts_{panel}.parquet``: every forecast behind them (y, y_hat,
  the prevailing-mean benchmark, the chosen lambda), for Table B1 and Figure
  B1. Panel G's are committed. Panel R's go to OUTPUT_DIR and are never
  committed, because their target is built from CRSP's index level.
- ``finance1_r2oos_robustness_{panel}.csv`` (committed): the same with a
  ``target`` column, for the robustness rows, which use ``ROBUSTNESS_N_SEEDS``
  seeds:

  - ``build_predictors.FINANCE1_TARGET_RFCOMP``: GLP's premium with the
    compounded monthly risk-free rate. The team plan (Section 2.3, item 3) runs
    Finance 1 under both annual risk-free conventions, and this row differs
    from the main target only in the risk-free rate.
  - Four premium definitions built from CRSP's S&P 500 return (simple or log
    premium, each with Goyal's or the compounded risk-free rate).

The results are committed, so doit does not rerun this script on its own.
``doit -a run_finance1:G`` reruns Panel G, from Goyal's data (no WRDS needed),
and ``doit -a run_finance1:R`` reruns Panel R, which needs the WRDS pulls. Each
panel takes about 45 minutes on an 8-core, 16-thread machine, mostly for the
random forest. Every (panel, target, model, seed) is one job in a single queue
spread over the CPU cores, slowest models first; results do not depend on the
number of workers. Finished (panel, target, model) blocks are saved under
``OUTPUT_DIR/finance1_runs/``, and ``--resume`` reuses them after an
interruption (only use it if the code has not changed since).

Usage::

    python src/run_finance1.py --panels G      # what `doit -a run_finance1:G` runs
    python src/run_finance1.py                 # both panels

A shorter run would overwrite the committed files, so send it elsewhere::

    python src/run_finance1.py --models OLS NN_l2 --n-seeds 3 --skip-robustness --MANUAL_DATA_DIR=_output/short
"""

import argparse
import time
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

import build_predictors as bp
import expanding_window as ew
import finance1_files as files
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
## The main target is GLP's premium with Goyal's Rfree (bp.FINANCE1_TARGET).
## Robustness rows: the same premium with the compounded rf, which isolates the
## risk-free convention, and the four premia built from CRSP's return (simple or
## log; Goyal's or compounded rf).
PREMIA = ["eq_prem", "eq_prem_log", "eq_prem_rfcomp", "eq_prem_log_rfcomp"]
ROBUSTNESS_TARGETS = [bp.FINANCE1_TARGET_RFCOMP, *PREMIA]

CHECKPOINT_DIR = "finance1_runs"


def make_model(name, seed):
    """A fresh, unfitted model; ``seed`` sets all of its randomness."""
    factories = {
        "OLS": lambda: models.MinNormOLS(),
        # Ridge and Lasso: Emilio's penalized.py (team plan, Section 3).
        "Ridge": lambda: models.GlmnetCV("ridge", seed),
        "Lasso": lambda: models.GlmnetCV("lasso", seed),
        # n_jobs=1: the runner already spreads seeds over the cores.
        "RF": lambda: models.SubbaggedForest(seed, n_jobs=1),
        "GBRT": lambda: models.TunedGBRT(seed),
        "NN_l2": lambda: models.PenalizedNet("l2", seed),
        "NN_l1": lambda: models.PenalizedNet("l1", seed),
    }
    return factories[name]()


MODELS = ["Ridge", "Lasso", "OLS", "RF", "GBRT", "NN_l2", "NN_l1"]
DETERMINISTIC_MODELS = {"OLS"}


def seeds_for(model, n_seeds):
    """Seeds 0..n_seeds-1 for a stochastic model; a single seed 0 for OLS."""
    return [0] if model in DETERMINISTIC_MODELS else list(range(n_seeds))


def run_one(
    panel_data, panel, target, model, seed, end=REPLICATION_END, start=FORECAST_START
):
    """Forecasts of one model under one seed, labelled for stacking."""
    out = ew.run(
        panel_data,
        make_model(model, seed),
        start,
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


## Slowest first, so the long jobs start early and the short ones fill the gaps.
MODEL_COST_ORDER = ["RF", "GBRT", "NN_l2", "NN_l1", "Lasso", "Ridge", "OLS"]


def checkpoint_path(checkpoint_dir, block):
    """File holding one finished (panel, target, model, n_seeds) block."""
    panel, target, model, n_seeds = block
    return checkpoint_dir / f"{panel}_{target}_{model}_{n_seeds}seeds.parquet"


def run_blocks(blocks, n_jobs, output_dir, resume, data_dir=DATA_DIR):
    """Run every (panel, target, model, n_seeds) block as ONE queue of (block, seed) jobs.

    A single queue keeps every core busy: blocks with few seeds (OLS, the
    robustness rows) no longer leave cores idle, and the slowest models go
    first. Each block is saved as soon as all its seeds are back.
    """
    checkpoint_dir = output_dir / CHECKPOINT_DIR
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    done, todo = {}, []
    for block in blocks:
        path = checkpoint_path(checkpoint_dir, block)
        if resume and path.exists():
            print(f"  reused {path.name}")
            done[block] = pd.read_parquet(path)
        else:
            todo.append(block)
    todo.sort(key=lambda block: MODEL_COST_ORDER.index(block[2]))

    panels = {panel: bp.load_finance1_panel(panel, data_dir) for panel, *_ in todo}
    jobs = [(block, seed) for block in todo for seed in seeds_for(block[2], block[3])]
    remaining = {block: len(seeds_for(block[2], block[3])) for block in todo}
    pieces = {block: [] for block in todo}
    started = time.perf_counter()
    results = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(run_one)(panels[block[0]], block[0], block[1], block[2], seed)
        for block, seed in jobs
    )
    for (block, _), piece in zip(jobs, results):
        pieces[block].append(piece)
        remaining[block] -= 1
        if remaining[block] == 0:
            done[block] = pd.concat(pieces.pop(block), ignore_index=True)
            done[block].to_parquet(checkpoint_path(checkpoint_dir, block))
            minutes = (time.perf_counter() - started) / 60
            print(f"  {' '.join(map(str, block[:3]))} done after {minutes:.1f} min")
    return pd.concat([done[block] for block in blocks], ignore_index=True)


def make_blocks(panels, targets, model_names, n_seeds):
    """Every (panel, target, model, n_seeds) combination."""
    return [
        (panel, target, model, n_seeds)
        for panel in panels
        for target in targets
        for model in model_names
    ]


def run_all(
    panels, targets, model_names, n_seeds, n_jobs, output_dir, resume, data_dir=DATA_DIR
):
    """Every block for the given panels, targets and models, stacked."""
    blocks = make_blocks(panels, targets, model_names, n_seeds)
    return run_blocks(blocks, n_jobs, output_dir, resume, data_dir)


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
    target = bp.FINANCE1_TARGET
    blocks = make_blocks(args.panels, [target], args.models, args.n_seeds)
    print(f"Main target {target}: panels {args.panels}, {args.n_seeds} seeds")
    if not args.skip_robustness:
        blocks += make_blocks(
            args.panels, ROBUSTNESS_TARGETS, args.models, args.robustness_n_seeds
        )
        print(f"Robustness {ROBUSTNESS_TARGETS}: {args.robustness_n_seeds} seeds")
    forecasts = run_blocks(blocks, args.n_jobs, OUTPUT_DIR, args.resume, DATA_DIR)
    table = r2oos_table(forecasts)
    main_rows = table[table["target"] == target]
    print(main_rows.groupby(["panel", "model"], sort=False)["r2oos"].median().round(2))

    ## One set of files per panel, so each panel can be rerun on its own.
    for panel in args.panels:
        on_panel = (forecasts["panel"] == panel) & (forecasts["target"] == target)
        main_run = forecasts[on_panel].drop(columns="target").reset_index(drop=True)
        main_run.to_parquet(_writable(files.forecasts(panel)))
        rows = table[table["panel"] == panel]
        results = rows[rows["target"] == target].drop(columns="target")
        results.to_csv(_writable(files.results(panel)), index=False)
        if not args.skip_robustness:
            robustness = rows[rows["target"] != target]
            robustness.to_csv(_writable(files.robustness(panel)), index=False)


def _writable(path):
    """``path``, after creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


if __name__ == "__main__":
    main()
