"""Tests for run_update.py on a synthetic panel through 2025 (no data or long runs needed)."""

import numpy as np
import pandas as pd
import pytest

import build_predictors as bp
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
