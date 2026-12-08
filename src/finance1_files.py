"""Where Finance 1 keeps its results: one place for the runs, the exhibits, the tests and dodo.py.

The long Finance 1 runs are opt-in, like the Monte Carlo's. Their results are
committed under MANUAL_DATA_DIR, so a clean clone builds Tables B1 and C2,
Figures B1 and C2 and the report's numbers without rerunning them (about two
and a half hours) and without WRDS. Only files that are safe to share are
committed:

- aggregates: R2oos for every panel, model and seed (the main target, the
  robustness rows and the update), the diagnostics behind rules 3 and 4
  (R2oos, and the networks' cross-validation choices of lambda), and the lines
  of Figure C2 (each model's cumulative gain over the benchmark, by year);
- the Panel G forecasts, which are built from Goyal's posted data.

The Panel R forecasts, the replication's and the update's, are never committed:
their target is built from CRSP's index level, which is licensed through WRDS.
They are written to OUTPUT_DIR, which git ignores.
"""

from pathlib import Path

from settings import config

MANUAL_DATA_DIR = Path(config("MANUAL_DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))

PANELS = ("G", "R")
## Panel G is built from Goyal's posted data, so its forecasts can be committed.
## Panel R's target comes from CRSP (WRDS), so its forecasts stay out of git.
COMMITTED_FORECAST_PANELS = ("G",)


def results(panel):
    """R2oos for the main target, one row per model and seed (committed)."""
    return MANUAL_DATA_DIR / f"finance1_r2oos_{panel}.csv"


def robustness(panel):
    """R2oos for the robustness rows, one row per target, model and seed (committed)."""
    return MANUAL_DATA_DIR / f"finance1_r2oos_robustness_{panel}.csv"


def forecasts(panel):
    """Every forecast behind ``results(panel)``: committed for Panel G only."""
    folder = MANUAL_DATA_DIR if panel in COMMITTED_FORECAST_PANELS else OUTPUT_DIR
    return folder / f"finance1_forecasts_{panel}.parquet"


def rf_cv_trees():
    """Rule 3: the forest scored with 50 and 500 cross-validation trees (committed)."""
    return MANUAL_DATA_DIR / "finance1_rf_cv_trees.csv"


def nn_wide_grid():
    """Rule 4: the networks' cross-validation choices on the wider grid (committed)."""
    return MANUAL_DATA_DIR / "finance1_nn_wide_grid.csv"


def nn_centred():
    """Rule 4's robustness run, on the centred grid (committed)."""
    return MANUAL_DATA_DIR / "finance1_nn_centred.csv"


def update_results():
    """The update's R2oos over 1965 to Panel R's last year, per model and seed (committed)."""
    return MANUAL_DATA_DIR / "finance1_update_r2oos.csv"


def update_cumulative_gain():
    """Figure C2's lines: each model's cumulative gain by year, under its median seed (committed)."""
    return MANUAL_DATA_DIR / "finance1_update_cumulative_gain.csv"


def update_forecasts():
    """The update's Panel R forecasts through the last year: never committed (CRSP)."""
    return OUTPUT_DIR / "finance1_update_forecasts.parquet"


def update_files():
    """The results of run_update.py that are committed."""
    return [update_results(), update_cumulative_gain()]


def replication_files():
    """The results of run_finance1.py and run_finance1_rules.py that are committed."""
    return [
        *(results(panel) for panel in PANELS),
        *(robustness(panel) for panel in PANELS),
        *(forecasts(panel) for panel in COMMITTED_FORECAST_PANELS),
        rf_cv_trees(),
        nn_wide_grid(),
        nn_centred(),
    ]
