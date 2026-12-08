"""Tests for Tables B1 and C2 and Figures B1 and C2 on synthetic results (no long run needed)."""

import numpy as np
import pandas as pd
import pytest

import expanding_window as ew
import finance1_exhibits as fx
import finance1_files as files


def _synthetic_run(
    models=("OLS", "RF", "GBRT"), n_seeds=5, seed=0, panels=("G", "R"), end_year=2021
):
    """Fake forecasts and R2oos in run_finance1.py's formats, 1965 to ``end_year``."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1965-12-31", f"{end_year}-12-31", freq="YE")
    y = rng.standard_normal(len(dates))
    rows = []
    for panel in panels:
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


def _synthetic_robustness(results, n_seeds=3):
    """Fake robustness rows: the first seeds of every run, shifted, for each other target."""
    first = results[results["seed"] < n_seeds]
    targets = [t for t, _, _ in fx.ROBUSTNESS_COLUMNS if t != fx.MAIN_TARGET]
    return pd.concat(
        [
            first.assign(target=t, r2oos=first["r2oos"] + k)
            for k, t in enumerate(targets)
        ],
        ignore_index=True,
    )


def test_table_numbers_use_a_minus_sign():
    assert fx._number(-1.5) == "$-$1.50"
    assert fx._number(-0.004) == "0.00"  # no sign on a rounded zero
    assert fx._number(2.345) == "2.35"


def test_robustness_targets_are_the_runners():
    rf = pytest.importorskip("run_finance1")
    targets = [t for t, _, _ in fx.ROBUSTNESS_COLUMNS]
    assert fx.MAIN_TARGET == rf.bp.FINANCE1_TARGET
    assert fx.RFCOMP_TARGET == rf.bp.FINANCE1_TARGET_RFCOMP
    assert sorted(targets) == sorted([rf.bp.FINANCE1_TARGET, *rf.ROBUSTNESS_TARGETS])


def test_robustness_table_compares_targets_on_the_same_seeds():
    results, _ = _synthetic_run()
    robustness = _synthetic_robustness(results)
    table = fx.table_b1_robustness(results, robustness)
    assert list(table.columns) == ["panel", "model"] + [
        t for t, _, _ in fx.ROBUSTNESS_COLUMNS
    ]
    assert list(table["model"]) == 2 * list(fx.PAPER_R2OOS)  # G block, then R
    rf = table.set_index(["panel", "model"]).loc[("G", "RF")]
    g = results[(results["panel"] == "G") & (results["model"] == "RF")]
    first = g[g["seed"] < 3]["r2oos"]  # the robustness rows' seeds, not all five
    assert rf[fx.MAIN_TARGET] == pytest.approx(first.median())
    assert rf[fx.RFCOMP_TARGET] == pytest.approx(first.median() + 0)
    assert rf["eq_prem"] == pytest.approx(first.median() + 1)
    latex = fx.table_b1_robustness_latex(table)
    assert r"\textit{Panel G}" in latex and r"\textit{Panel R}" in latex
    assert r"\multicolumn{2}{c}{GLP's premium}" in latex
    assert r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}" in latex
    ridge = next(line for line in latex.splitlines() if line.startswith("Ridge"))
    assert ridge.count("--") == 6  # Ridge not run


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
        robustness = _synthetic_robustness(results[results["panel"] == panel])
        robustness.to_csv(files.robustness(panel), index=False)


def test_main_writes_table_and_figure_files_from_the_committed_results(
    committed, tmp_path
):
    """Table B1 and Figure B1 need only the committed files, not Panel R's forecasts."""
    results, forecasts = _synthetic_run()
    _commit(results, forecasts)
    files.forecasts("R").unlink()  # never committed: a clean clone has no copy
    fx.main(tmp_path)
    for name in [
        "table_b1.csv",
        "table_b1.tex",
        "table_b1_robustness.csv",
        "table_b1_robustness.tex",
        "figure_b1.html",
        "figure_b1.png",
    ]:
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


def _commit_update(end_year=2025):
    """Save a synthetic update where run_update.py saves a real one; returns its forecasts.

    The R2oos, with its end year, and Figure C2's cumulative gains are committed;
    the forecasts are not, so a test that wants them writes them itself.
    """
    update_results, update_forecasts = _synthetic_run(
        panels=("R",), end_year=end_year, seed=1
    )
    update_results.assign(end_year=end_year).to_csv(files.update_results(), index=False)
    gains = fx.update_cumulative_gain(update_results, update_forecasts)
    gains.to_csv(files.update_cumulative_gain(), index=False)
    return update_forecasts


def test_main_update_builds_table_c2_and_the_verdict_from_committed_files(
    committed, tmp_path
):
    """No forecasts at all: Table C2 and the verdict read committed R2oos only."""
    results, forecasts = _synthetic_run()
    _commit(results, forecasts)
    files.forecasts("R").unlink()  # never committed
    _commit_update(end_year=2025)
    fx.main_update(tmp_path)
    for name in ["table_c2.csv", "table_c2.tex", "update_verdict.txt"]:
        assert (tmp_path / name).stat().st_size > 0
    table = pd.read_csv(tmp_path / "table_c2.csv")
    assert "Rebuilt (R), 1965-2025" in table.columns  # the committed end year
    assert "2025" in (tmp_path / "update_verdict.txt").read_text(encoding="utf-8")
    assert not (tmp_path / "figure_c2.png").exists()  # main_figure_c2's job


def test_main_update_prints_the_verdict_in_a_windows_console_encoding(
    committed, tmp_path, capsys, monkeypatch
):
    """doit relays the output through its own stdout, which on Windows may be cp1252."""
    results, forecasts = _synthetic_run()
    _commit(results, forecasts)
    _commit_update(end_year=2025)
    monkeypatch.setattr(fx, "verdict_checks", lambda medians: [("NN(ℓ2) > 0", False)])
    fx.main_update(tmp_path)
    assert "NN(ℓ2) > 0" in (tmp_path / "update_verdict.txt").read_text(encoding="utf-8")
    printed = capsys.readouterr().out
    assert "NN(l2) > 0" in printed
    printed.encode("cp1252")  # raises UnicodeEncodeError on "ℓ"


def test_update_end_year_refuses_r2oos_from_runs_with_different_end_years():
    mixed = pd.DataFrame({"model": ["OLS", "RF"], "end_year": [2024, 2025]})
    with pytest.raises(ValueError, match="mixes end years"):
        fx.update_end_year(mixed)


def test_update_cumulative_gain_holds_figure_c2s_lines_under_each_models_median_seed():
    """The committed table gives back the paths Figure B1's code draws from the forecasts."""
    update_results, update_forecasts = _synthetic_run(
        panels=("R",), end_year=2025, seed=1
    )
    gains = fx.update_cumulative_gain(update_results, update_forecasts)
    assert list(gains.columns) == ["panel", "model", "seed", "year", "cumulative_gain"]
    paths = fx.figure_b1_paths(update_results, update_forecasts, panel="R")
    back = fx.cumulative_gain_paths(gains)
    assert list(back) == list(paths) == ["OLS", "RF", "GBRT"]  # the paper's order
    for model, path in paths.items():
        pd.testing.assert_series_equal(back[model], path, check_index_type=False)
        seed = fx.median_seed(update_results, "R", model)
        assert set(gains.loc[gains["model"] == model, "seed"]) == {seed}
    fx.check_gains_match(gains, update_results, 2025)  # matches its own run


def test_figure_c2_is_drawn_from_committed_files_alone(committed, tmp_path):
    """A clean clone has no Panel R forecasts; Figure C2 reads the committed gains."""
    _commit_update()
    assert not files.update_forecasts().exists()  # never committed
    fx.main_figure_c2(tmp_path)
    for name in ["figure_c2.html", "figure_c2.png"]:
        assert (tmp_path / name).stat().st_size > 0


@pytest.mark.parametrize("change", ["other run", "other end year", "other seed"])
def test_figure_c2_refuses_gains_that_do_not_match_the_committed_r2oos(
    committed, tmp_path, change
):
    """Each line must be its median seed's, end at its R2oos, in the committed end year."""
    _commit_update()
    gains = pd.read_csv(files.update_cumulative_gain())
    if change == "other run":
        gains["cumulative_gain"] += 0.1
    elif change == "other end year":
        gains = gains[gains["year"] < 2025]
    else:
        gains.loc[gains["model"] == "RF", "seed"] += 1
    gains.to_csv(files.update_cumulative_gain(), index=False)
    with pytest.raises(ValueError, match="does not match"):
        fx.main_figure_c2(tmp_path)
    assert not list(tmp_path.glob("figure_c2.*"))
