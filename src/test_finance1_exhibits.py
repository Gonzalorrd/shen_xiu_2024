"""Tests for Table B1 and Figure B1 on synthetic results (no long run needed)."""

import numpy as np
import pandas as pd
import pytest

import expanding_window as ew
import finance1_exhibits as fx
import finance1_files as files


def _synthetic_run(models=("OLS", "RF", "GBRT"), n_seeds=5, seed=0):
    """Fake forecasts and R2oos in run_finance1.py's formats, Panels G and R."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1965-12-31", "2021-12-31", freq="YE")
    y = rng.standard_normal(len(dates))
    rows = []
    for panel in ("G", "R"):
        for model in models:
            for s in [0] if model == "OLS" else range(n_seeds):
                rows.append(
                    pd.DataFrame(
                        {
                            "panel": panel, "model": model, "seed": s, "date": dates,
                            "y": y, "benchmark": 0.0,
                            "y_hat": 0.5 * y + rng.standard_normal(len(dates)),
                        }
                    )
                )  # fmt: skip
    forecasts = pd.concat(rows, ignore_index=True)
    keys = ["panel", "model", "seed"]
    results = forecasts.groupby(keys).apply(ew.r2oos, include_groups=False)
    return results.rename("r2oos").reset_index(), forecasts


def test_paper_values_match_the_pre_registered_tests():
    """The paper's numbers shown in Table B1 are the ones test_finance1.py checks."""
    tf = pytest.importorskip("test_finance1")
    assert fx.PAPER_R2OOS == tf.PAPER_R2OOS


def test_table_b1_has_every_model_in_paper_order_with_dashes_for_missing():
    results, _ = _synthetic_run()
    table = fx.table_b1(results)
    assert list(table["model"]) == list(fx.PAPER_R2OOS)
    rf = table.set_index("model").loc["RF"]
    seeds = results[(results["panel"] == "G") & (results["model"] == "RF")]["r2oos"]
    assert rf["G_median"] == pytest.approx(seeds.median())
    assert rf["G_low"] == pytest.approx(seeds.quantile(0.05))
    latex = fx.table_b1_latex(table)
    ridge_line = next(line for line in latex.splitlines() if line.startswith("Ridge"))
    assert ridge_line.count("--") == 2  # not run yet, both panels
    ols_line = next(line for line in latex.splitlines() if line.startswith("OLS"))
    assert "[" not in ols_line  # one seed: no band


def test_median_seed_has_the_median_r2oos():
    results = pd.DataFrame(
        {
            "panel": "G",
            "model": "RF",
            "seed": range(5),
            "r2oos": [3.0, -1.0, 2.0, 0.5, 9.0],
        }
    )
    assert fx.median_seed(results, "G", "RF") == 2  # r2oos 2.0 is the median


def test_cumulative_gain_ends_at_r2oos_and_starts_from_the_first_year():
    _, forecasts = _synthetic_run(models=("OLS",))
    rows = forecasts[forecasts["panel"] == "G"]
    path = fx.cumulative_gain(rows)
    assert len(path) == 57 and path.index[0] == 1965 and path.index[-1] == 2021
    assert path.iloc[-1] == pytest.approx(ew.r2oos(rows))


def test_close_end_labels_are_pulled_apart():
    assert fx.label_offsets([-43.6, -46.9], span=80) == [7, -7]
    assert fx.label_offsets([-46.9, -43.6], span=80) == [-7, 7]
    assert fx.label_offsets([-27.9, -43.2], span=80) == [0, 0]  # far enough apart
    assert fx.label_offsets([-26.5], span=30) == [0]


def test_figure_paths_use_each_models_median_seed():
    results, forecasts = _synthetic_run()
    paths = fx.figure_b1_paths(results, forecasts)
    assert set(paths) == {"OLS", "RF", "GBRT"}
    rf = results[(results["panel"] == "G") & (results["model"] == "RF")]
    assert paths["RF"].iloc[-1] == pytest.approx(
        rf.set_index("seed").loc[fx.median_seed(results, "G", "RF"), "r2oos"]
    )


@pytest.fixture
def committed(tmp_path, monkeypatch):
    """Point finance1_files at temporary folders; returns the committed-results one."""
    manual, output = tmp_path / "manual", tmp_path / "output"
    manual.mkdir()
    output.mkdir()
    monkeypatch.setattr(files, "MANUAL_DATA_DIR", manual)
    monkeypatch.setattr(files, "OUTPUT_DIR", output)
    return manual


def _commit(results, forecasts):
    """Save a synthetic run where run_finance1.py saves a real one."""
    for panel in files.PANELS:
        results[results["panel"] == panel].to_csv(files.results(panel), index=False)
        on_panel = forecasts[forecasts["panel"] == panel]
        on_panel.to_parquet(files.forecasts(panel))


def test_main_writes_table_and_figure_files_from_the_committed_results(
    committed, tmp_path
):
    """Table B1 and Figure B1 need only the committed files, not Panel R's forecasts."""
    results, forecasts = _synthetic_run()
    _commit(results, forecasts)
    files.forecasts("R").unlink()  # never committed: a clean clone has no copy
    fx.main(tmp_path)
    for name in ["table_b1.csv", "table_b1.tex", "figure_b1.html", "figure_b1.png"]:
        assert (tmp_path / name).stat().st_size > 0
    table = pd.read_csv(tmp_path / "table_b1.csv").set_index("model")
    run = ["OLS", "RF", "GBRT"]  # the synthetic run's models
    assert table.loc[run, "R_n_seeds"].notna().all()  # Panel R, from its R2oos file


###############################################################################
## Update: Table C2, verdict, Figure C2
###############################################################################


def test_verdict_checks_follow_the_papers_signs_and_rankings():
    medians = {"OLS": -90.0, "RF": 1.0, "GBRT": -10.0, "NN_l2": 2.0, "NN_l1": -5.0}
    checks = dict(fx.verdict_checks(medians))
    assert checks["RF > 0"] is True and checks["GBRT < 0"] is True
    assert checks["RF > GBRT"] is True and checks["NN(ℓ2) > NN(ℓ1)"] is True
    assert checks["Ridge > 0"] is None and checks["Ridge > Lasso"] is None  # not run
    medians["RF"] = -20.0
    checks = dict(fx.verdict_checks(medians))
    assert checks["RF > 0"] is False and checks["RF > GBRT"] is False


def test_verdict_text_says_held_up_only_when_every_tested_check_passes():
    ok = fx.verdict_text([("RF > 0", True), ("Ridge > 0", None)], 2025)
    assert "held up" in ok and "did not" not in ok and "Ridge > 0" in ok
    assert "4 years after 2021 are too few" in ok
    bad = fx.verdict_text([("RF > 0", False), ("GBRT < 0", True)], 2025)
    assert "did not fully hold up" in bad and "1 of 2" in bad and "RF > 0" in bad


def test_table_c2_shows_the_three_ways(tmp_path):
    results, _ = _synthetic_run()
    update = results[results["panel"] == "R"].drop(columns="panel").assign(r2oos=1.0)
    table = fx.table_c2(results, update, 2025)
    assert list(table.columns) == [
        "model", "Paper", "Goyal (G), 1965-2021", "Rebuilt (R), 1965-2021",
        "Rebuilt (R), 1965-2025",
    ]  # fmt: skip
    rf = table.set_index("model").loc["RF"]
    g = results[(results["panel"] == "G") & (results["model"] == "RF")]["r2oos"]
    assert rf["Goyal (G), 1965-2021"] == pytest.approx(g.median())
    assert rf["Rebuilt (R), 1965-2025"] == 1.0
    assert "--" in fx.table_c2_latex(table)  # Ridge and Lasso not run


def test_main_update_writes_table_verdict_and_figure(tmp_path):
    results, forecasts = _synthetic_run()
    results.to_csv(tmp_path / fx.RESULTS_FILE, index=False)
    update_forecasts = forecasts[forecasts["panel"] == "R"]
    update_forecasts.to_parquet(tmp_path / fx.UPDATE_FORECASTS_FILE)
    update = update_forecasts.groupby(["model", "seed"]).apply(
        ew.r2oos, include_groups=False
    )
    update.rename("r2oos").reset_index().to_csv(
        tmp_path / fx.UPDATE_RESULTS_FILE, index=False
    )
    fx.main_update(tmp_path)
    for name in [
        "table_c2.csv",
        "table_c2.tex",
        "update_verdict.txt",
        "figure_c2.html",
        "figure_c2.png",
    ]:
        assert (tmp_path / name).stat().st_size > 0
