"""Tests for run_finance1.py on a small synthetic panel (no data or long runs needed).

They check the output contract that test_finance1.py reads, the seed layout,
that results do not depend on the number of workers, and that --resume reuses
finished blocks.
"""

import numpy as np
import pandas as pd
import pytest

import build_predictors as bp
import run_finance1 as rf

FAST_MODELS = ["OLS", "NN_l1"]  # the two quickest; enough to exercise the runner
N_FORECASTS = 57  # 1965-2021
TARGET = bp.FINANCE1_TARGET


@pytest.fixture
def data_dir(tmp_path):
    """A synthetic annual Finance 1 Panel G for 1947-2021, saved like the real one."""
    years = pd.date_range("1947-12-31", "2021-12-31", freq="YE", name="date")
    rng = np.random.default_rng(0)
    columns = bp.FINANCE1_PREDICTORS + bp.FINANCE1_TARGET_COLUMNS
    panel = pd.DataFrame(
        rng.standard_normal((len(years), len(columns))), years, columns
    )
    panel.to_parquet(tmp_path / bp.finance1_file_name("G"))
    return tmp_path


def test_ols_runs_once_and_stochastic_models_once_per_seed():
    assert rf.seeds_for("OLS", 50) == [0]
    assert rf.seeds_for("RF", 50) == list(range(50))


def test_every_model_has_a_factory_with_fresh_instances():
    for name in rf.MODELS:
        assert rf.make_model(name, 1) is not rf.make_model(name, 1)


def test_robustness_targets_are_glp_with_rf_comp_and_the_four_crsp_premia():
    """GLP's premium is the main target. The robustness rows are the same premium
    with the compounded risk-free rate, then the four CRSP premia."""
    assert set(rf.PREMIA) <= set(bp.TARGET_COLUMNS)
    assert bp.FINANCE1_TARGET_RFCOMP in bp.FINANCE1_TARGET_COLUMNS
    assert rf.ROBUSTNESS_TARGETS == [bp.FINANCE1_TARGET_RFCOMP, *rf.PREMIA]
    assert bp.FINANCE1_TARGET not in rf.ROBUSTNESS_TARGETS


def test_run_all_gives_57_forecasts_per_model_and_seed(data_dir, tmp_path):
    out = rf.run_all(["G"], [TARGET], FAST_MODELS, 2, 1, tmp_path, False, data_dir)
    sizes = out.groupby(["model", "seed"]).size()
    assert sizes.to_dict() == {("NN_l1", 0): 57, ("NN_l1", 1): 57, ("OLS", 0): 57}
    assert out["date"].dt.year.min() == 1965 and out["date"].dt.year.max() == 2021
    assert out["y_hat"].notna().all()


def test_results_do_not_depend_on_the_number_of_workers(data_dir, tmp_path):
    serial = rf.run_all(
        ["G"], [TARGET], ["NN_l1"], 2, 1, tmp_path / "a", False, data_dir
    )
    parallel = rf.run_all(
        ["G"], [TARGET], ["NN_l1"], 2, 2, tmp_path / "b", False, data_dir
    )
    pd.testing.assert_frame_equal(serial, parallel)


def test_resume_reuses_finished_blocks(data_dir, tmp_path):
    rf.run_all(["G"], [TARGET], ["OLS"], 1, 1, tmp_path, False, data_dir)
    (checkpoint,) = (tmp_path / rf.CHECKPOINT_DIR).glob("*.parquet")
    marked = pd.read_parquet(checkpoint).assign(y_hat=123.0)
    marked.to_parquet(checkpoint)
    reused = rf.run_all(["G"], [TARGET], ["OLS"], 1, 1, tmp_path, True, data_dir)
    assert (reused["y_hat"] == 123.0).all()
    rerun = rf.run_all(["G"], [TARGET], ["OLS"], 1, 1, tmp_path, False, data_dir)
    assert (rerun["y_hat"] != 123.0).all()


def test_main_writes_the_results_contract(data_dir, tmp_path, monkeypatch):
    """finance1_r2oos.csv has panel, model, seed, r2oos: what test_finance1.py reads."""
    output_dir = tmp_path / "output"
    monkeypatch.setattr(rf, "DATA_DIR", data_dir)
    monkeypatch.setattr(rf, "OUTPUT_DIR", output_dir)
    rf.main(["--panels", "G", "--models", *FAST_MODELS, "--n-seeds", "2",
             "--robustness-n-seeds", "1", "--n-jobs", "1"])  # fmt: skip

    results = pd.read_csv(output_dir / rf.RESULTS_FILE)
    assert list(results.columns) == ["panel", "model", "seed", "r2oos"]
    assert len(results) == 3  # OLS once, NN_l1 under 2 seeds
    forecasts = pd.read_parquet(output_dir / rf.FORECASTS_FILE)
    assert len(forecasts) == 3 * N_FORECASTS

    robustness = pd.read_csv(output_dir / rf.ROBUSTNESS_FILE)
    assert list(robustness.columns) == ["panel", "target", "model", "seed", "r2oos"]
    assert set(robustness["target"]) == set(rf.ROBUSTNESS_TARGETS)
    assert len(robustness) == 5 * 2  # five targets x (OLS + one NN_l1 seed)
