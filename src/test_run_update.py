"""Tests for run_update.py on a synthetic panel through 2025 (no data or long runs needed)."""

import numpy as np
import pandas as pd
import pytest

import build_predictors as bp
import expanding_window as ew
import finance1_files as files
import run_finance1 as rf
import run_update as ru

TARGET = bp.FINANCE1_TARGET


@pytest.fixture
def panel():
    """A synthetic annual Finance 1 panel for 1947-2025."""
    years = pd.date_range("1947-12-31", "2025-12-31", freq="YE", name="date")
    rng = np.random.default_rng(3)
    columns = bp.FINANCE1_PREDICTORS + bp.FINANCE1_TARGET_COLUMNS
    return pd.DataFrame(rng.standard_normal((len(years), len(columns))), years, columns)


def test_update_ends_at_the_panels_last_year(panel):
    assert ru.last_year(panel) == "2025"
    assert ru.NEW_YEARS_START == "2022"


@pytest.mark.parametrize("model", ["OLS", "NN_l1"])
def test_replication_plus_new_years_equals_a_full_1965_2025_run(panel, model):
    """Appending 2022-2025 to the 1965-2021 forecasts is exactly a 1965-2025 run."""
    seed = 1
    replication = rf.run_one(panel, "R", TARGET, model, seed).drop(columns="target")
    new_years = ru.new_year_forecasts(panel, [(model, seed)], "2025", n_jobs=1)
    extended = ru.extend(replication, new_years)
    full = rf.run_one(panel, "R", TARGET, model, seed, end="2025").drop(
        columns="target"
    )
    assert len(extended) == 61  # 1965-2025
    pd.testing.assert_frame_equal(extended, full)


def test_extend_refuses_overlapping_years(panel):
    replication = rf.run_one(panel, "R", TARGET, "OLS", 0).drop(columns="target")
    with pytest.raises(ValueError, match="both"):
        ru.extend(replication, replication.tail(1))


@pytest.fixture
def folders(panel, tmp_path, monkeypatch):
    """Run main() on the synthetic Panel R, with its files in temporary folders."""
    data, manual, output = tmp_path / "data", tmp_path / "manual", tmp_path / "output"
    data.mkdir()
    panel.to_parquet(data / bp.finance1_file_name("R"))
    monkeypatch.setattr(ru, "DATA_DIR", data)
    monkeypatch.setattr(files, "MANUAL_DATA_DIR", manual)
    monkeypatch.setattr(files, "OUTPUT_DIR", output)
    return manual, output


def test_main_commits_the_r2oos_and_figure_c2s_gains_and_keeps_the_forecasts_local(
    panel, folders
):
    """The R2oos and Figure C2's cumulative gains go under MANUAL_DATA_DIR, which git
    tracks; the forecasts, whose target comes from CRSP, go to OUTPUT_DIR only."""
    manual, output = folders
    replication = rf.run_one(panel, "R", TARGET, "OLS", 0).drop(columns="target")
    files.forecasts("R").parent.mkdir(parents=True)
    replication.to_parquet(files.forecasts("R"))
    ru.main(["--n-jobs", "1"])

    results = pd.read_csv(files.update_results())
    assert files.update_results().parent == manual
    assert list(results.columns) == ["panel", "model", "seed", "r2oos", "end_year"]
    assert results["end_year"].tolist() == [2025]
    forecasts = pd.read_parquet(files.update_forecasts())
    assert files.update_forecasts().parent == output
    assert not list(manual.glob("*.parquet"))
    assert forecasts["date"].dt.year.max() == 2025 and len(forecasts) == 61
    assert results["r2oos"].iloc[0] == pytest.approx(ew.r2oos(forecasts))

    gains = pd.read_csv(files.update_cumulative_gain())
    assert files.update_cumulative_gain().parent == manual
    assert "y" not in gains.columns  # an aggregate, not the forecasts
    assert gains["year"].tolist() == list(range(1965, 2026))
    assert gains["cumulative_gain"].iloc[-1] == pytest.approx(results["r2oos"].iloc[0])


def test_main_needs_the_replications_panel_r_forecasts(folders):
    """They are never committed, so a clean clone must run run_finance1:R first."""
    with pytest.raises(FileNotFoundError, match="run_finance1:R"):
        ru.main(["--n-jobs", "1"])
