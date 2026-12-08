"""The committed Finance 1 results match the code that writes them (no long run needed).

The runs are opt-in (finance1_files.py), so doit never reruns them on its own,
and a file left over from an older configuration would go unnoticed. These
tests compare the committed files with run_finance1.py's,
run_finance1_rules.py's and run_update.py's settings: panels, models, seeds,
targets and forecast years. They also check that Figure C2's committed lines
come from the committed update run, and that no Panel R forecast is
committed, since its target comes from CRSP. They read only committed files,
so they run in CI.
"""

import pandas as pd
import pytest

import expanding_window as ew
import finance1_exhibits as fx
import finance1_files as files
import run_finance1 as rf
import run_finance1_rules as rr
import run_update as ru
from settings import config

N_FORECASTS = 57  # 1965-2021


def _read(path):
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def test_every_replication_file_is_committed():
    missing = [path.name for path in files.replication_files() if not path.exists()]
    assert not missing, f"Missing from {files.MANUAL_DATA_DIR}: {missing}"


def test_no_committed_file_holds_panel_r_forecasts():
    """Only aggregates and Panel G's forecasts: nothing committed carries Panel R's target."""
    for path in sorted(files.MANUAL_DATA_DIR.glob("finance1_*")):
        frame = _read(path)
        if "y" in frame.columns:
            panels = set(frame["panel"])
            assert panels <= set(files.COMMITTED_FORECAST_PANELS), path.name


@pytest.mark.parametrize("panel", files.PANELS)
def test_main_results_hold_every_model_under_the_runners_seeds(panel):
    results = pd.read_csv(files.results(panel))
    assert set(results["panel"]) == {panel}
    assert set(results["model"]) == set(rf.MODELS)
    for model, seeds in results.groupby("model")["seed"]:
        assert sorted(seeds) == rf.seeds_for(model, rf.N_SEEDS), model


@pytest.mark.parametrize("panel", files.PANELS)
def test_robustness_rows_hold_every_target_model_and_seed(panel):
    robustness = pd.read_csv(files.robustness(panel))
    assert set(robustness["panel"]) == {panel}
    assert set(robustness["target"]) == set(rf.ROBUSTNESS_TARGETS)
    assert set(robustness["model"]) == set(rf.MODELS)
    for (target, model), seeds in robustness.groupby(["target", "model"])["seed"]:
        expected = rf.seeds_for(model, rf.ROBUSTNESS_N_SEEDS)
        assert sorted(seeds) == expected, (target, model)


def test_panel_g_forecasts_reproduce_the_committed_r2oos():
    """The committed forecasts and R2oos come from the same run, over 1965-2021."""
    forecasts = pd.read_parquet(files.forecasts("G"))
    assert set(forecasts["panel"]) == {"G"}
    years = pd.DatetimeIndex(forecasts["date"]).year
    assert (years.min(), years.max()) == (
        int(rf.FORECAST_START),
        int(rf.REPLICATION_END),
    )
    assert (forecasts.groupby(["model", "seed"]).size() == N_FORECASTS).all()

    keys = ["model", "seed"]
    recomputed = forecasts.groupby(keys).apply(ew.r2oos, include_groups=False)
    committed = pd.read_csv(files.results("G")).set_index(keys)["r2oos"]
    pd.testing.assert_series_equal(
        recomputed.sort_index(), committed.sort_index(), check_names=False, rtol=1e-12
    )


def test_rule_3_holds_the_forest_on_its_panel_under_both_tree_counts():
    forest = pd.read_csv(files.rf_cv_trees())
    assert set(forest["panel"]) == {rr.RF_PANEL}
    assert set(forest["cv_trees"]) == set(rr.RF_CV_TREES)
    for trees, seeds in forest.groupby("cv_trees")["seed"]:
        assert sorted(seeds) == list(range(rr.RF_SEEDS)), trees


def test_rule_4_wide_grid_holds_both_networks_on_both_panels():
    wide = pd.read_csv(files.nn_wide_grid())
    assert set(wide["panel"]) == set(files.PANELS)
    assert set(wide["model"]) == set(rr.NETWORKS)
    for key, rows in wide.groupby(["panel", "model"]):
        assert sorted(rows["seed"].unique()) == list(range(rr.WIDE_SEEDS)), key
        assert (rows.groupby("seed").size() == N_FORECASTS).all(), key
    low, high = min(rr.WIDE_LOG_LAMBDAS), max(rr.WIDE_LOG_LAMBDAS)
    assert wide["log_lambda"].between(low, high).all()


def test_rule_4_robustness_runs_are_the_ones_the_rule_selects_on_its_grid():
    """Rule 4 recomputed from the committed choices picks the committed runs."""
    wide = pd.read_csv(files.nn_wide_grid())
    shares = rr.share_below(wide)
    selected = {net for net in rr.NETWORKS if rr.needs_robustness(shares, net)}
    centred = pd.read_csv(files.nn_centred())
    assert set(centred["model"]) == selected
    for network in selected:
        grid = rr.centred_grid(wide.loc[wide["model"] == network, "log_lambda"])
        rows = centred[centred["model"] == network]
        assert set(rows["panel"]) == set(files.PANELS)
        assert (rows["grid_low"] == grid[0]).all(), network
        assert (rows["grid_high"] == grid[-1]).all(), network
        assert (rows["grid_points"] == len(grid)).all(), network
        for panel, seeds in rows.groupby("panel")["seed"]:
            assert sorted(seeds) == list(range(rf.N_SEEDS)), (network, panel)


def test_the_update_files_are_committed():
    missing = [path.name for path in files.update_files() if not path.exists()]
    assert not missing, f"Missing from {files.MANUAL_DATA_DIR}: {missing}"


def test_the_update_covers_the_replications_panel_r_runs_through_end_date():
    """Every Panel R model and seed of the replication, over 1965 to END_DATE's year.

    The update is opt-in too, so a new END_DATE without ``doit -a run_update``
    fails here instead of going unnoticed.
    """
    update = pd.read_csv(files.update_results())
    assert set(update["panel"]) == {ru.UPDATE_PANEL}
    assert set(update["end_year"]) == {pd.Timestamp(config("END_DATE")).year}
    keys = ["model", "seed"]
    assert not update.duplicated(keys).any()
    replication = pd.read_csv(files.results(ru.UPDATE_PANEL))
    runs = set(replication[keys].itertuples(index=False, name=None))
    assert set(update[keys].itertuples(index=False, name=None)) == runs


def test_figure_c2s_lines_come_from_the_committed_update_run():
    """Every model's median seed, 1965 to END_DATE's year, ending at its committed R2oos."""
    update = pd.read_csv(files.update_results())
    gains = pd.read_csv(files.update_cumulative_gain())
    assert set(gains["panel"]) == {ru.UPDATE_PANEL}
    assert set(gains["model"]) == set(rf.MODELS)
    assert (gains.groupby("model")["year"].min() == int(rf.FORECAST_START)).all()
    fx.check_gains_match(gains, update, pd.Timestamp(config("END_DATE")).year)
