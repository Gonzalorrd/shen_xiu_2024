"""The update: the Finance 1 exercise on our rebuilt Panel R through the latest year.

Appendix C.4: identical design, models, grids and seeds as the replication
(run_finance1.py); only the end of the sample moves, to the last year in
Panel R, which follows END_DATE in settings.py (2025).

The replication already holds every Panel R forecast for 1965-2021. The
expanding window never looks ahead, and a model's randomness depends only on
its seed, so a 1965-2025 run would repeat those forecasts exactly; this script
computes only the new years (2022 onward) and appends them. A test checks that
this equals running 1965-2025 from scratch.

Outputs (``finance1_files.py`` says where each goes):

- ``finance1_update_forecasts.parquet``: Panel R forecasts, 1965 to the latest
  year, one row per model, seed and year (same columns as the replication's).
  Written to OUTPUT_DIR and never committed: the target comes from CRSP.
- ``finance1_update_r2oos.csv`` (committed): R2oos over 1965 to the latest
  year, one row per model and seed, with that year in ``end_year``. Table C2's
  third column.
- ``finance1_update_cumulative_gain.csv`` (committed): Figure C2's lines, each
  model's cumulative gain over the benchmark by year under its median seed
  (``finance1_exhibits.update_cumulative_gain``). An aggregate, like R2oos, so
  Figure C2 needs neither the forecasts nor WRDS.

The R2oos and the cumulative gains are committed, so doit does not rerun this
script on its own: ``doit -a run_update`` does, after ``doit -a
run_finance1:R`` has written the Panel R forecasts it extends. Both need
Panel R, so the WRDS pulls. A new END_DATE therefore takes a rerun on purpose.
"""

import argparse
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

import build_predictors as bp
import finance1_exhibits as fx
import finance1_files as files
import run_finance1 as rf
from settings import config

DATA_DIR = Path(config("DATA_DIR"))

UPDATE_PANEL = "R"
NEW_YEARS_START = str(int(rf.REPLICATION_END) + 1)  # 2022


def last_year(panel_data):
    """The latest forecastable year: the panel's last date (set by END_DATE)."""
    return str(panel_data.index.max().year)


def new_year_forecasts(panel_data, model_seeds, end, n_jobs=-1):
    """Forecasts for NEW_YEARS_START..end, for every (model, seed)."""
    pieces = Parallel(n_jobs=n_jobs)(
        delayed(rf.run_one)(
            panel_data, UPDATE_PANEL, bp.FINANCE1_TARGET, model, seed, end=end,
            start=NEW_YEARS_START,
        )
        for model, seed in model_seeds
    )  # fmt: skip
    return pd.concat(pieces, ignore_index=True).drop(columns="target")


def extend(replication, new_years):
    """Replication forecasts for Panel R followed by the new years, per model and seed."""
    old = replication[replication["panel"] == UPDATE_PANEL]
    keys = ["model", "seed", "date"]
    both = pd.concat([old, new_years], ignore_index=True).sort_values(keys)
    if both.duplicated(keys).any():
        raise ValueError(
            "A forecast year appears in both the replication and the new years."
        )
    return both.reset_index(drop=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-jobs", type=int, default=-1)
    args, _ = parser.parse_known_args(argv)  # ALL-CAPS options go to settings.config()

    source = files.forecasts(UPDATE_PANEL)
    if not source.exists():
        raise FileNotFoundError(
            f"{source} not found. The update extends the replication's Panel "
            f"{UPDATE_PANEL} forecasts, which are never committed: run "
            f"`doit -a run_finance1:{UPDATE_PANEL}` first."
        )
    replication = pd.read_parquet(source)
    panel_data = bp.load_finance1_panel(UPDATE_PANEL, DATA_DIR)
    end = last_year(panel_data)
    runs = replication.loc[replication["panel"] == UPDATE_PANEL, ["model", "seed"]]
    model_seeds = list(runs.drop_duplicates().itertuples(index=False, name=None))
    print(f"Update: Panel {UPDATE_PANEL}, new years {NEW_YEARS_START}-{end}, "
          f"{len(model_seeds)} model-seed runs")  # fmt: skip

    new_years = new_year_forecasts(panel_data, model_seeds, end, args.n_jobs)
    forecasts = extend(replication, new_years)
    files.update_forecasts().parent.mkdir(parents=True, exist_ok=True)
    forecasts.to_parquet(files.update_forecasts())
    labelled = forecasts.assign(target=bp.FINANCE1_TARGET)
    table = rf.r2oos_table(labelled).drop(columns="target").assign(end_year=int(end))
    files.update_results().parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(files.update_results(), index=False)
    gains = fx.update_cumulative_gain(table, forecasts)
    gains.to_csv(files.update_cumulative_gain(), index=False)
    print(table.groupby("model", sort=False)["r2oos"].median().round(2))


if __name__ == "__main__":
    main()
