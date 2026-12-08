"""Tests for make_monte_carlo_numbers.py: the numbers file the report reads.

The report prints every Monte Carlo statistic with \\stat{name}, so the names and the values
written here must match the comparison table cell by cell, and the file must pass the
checks of write_latex_numbers (letters-only names, finite numbers, deliberate LaTeX
wrapped). Synthetic draws replace the Monte Carlo output.
"""

import pandas as pd
import pytest

import make_monte_carlo_numbers as mcn
import monte_carlo_exhibits as exhibits
import write_latex_numbers as wln
from settings import MC_SEED
from test_monte_carlo_exhibits import synthetic_draws


@pytest.fixture(scope="module")
def table():
    return exhibits.comparison_table(synthetic_draws(zeros_for=100))


def test_every_cell_gets_its_value_difference_and_paper_value(table):
    numbers = mcn.numbers_for_run("Glmnet", table)
    # Ridge at panel A (q = 0.2, R2 = 5%): #Zero is 100 against the paper's 97.
    assert numbers["mcGlmnetRidgeAZero"] == "100"
    assert numbers["mcPaperRidgeAZero"] == "97"
    assert numbers["mcGlmnetRidgeAZeroDiff"] == "3"
    # Q1 of that cell, formatted with three decimals and the math minus.
    row = table[(table.q == 0.2) & (table.r2 == 0.05) & (table.method == "ridge") & (table.statistic == "Q1")]
    assert numbers["mcGlmnetRidgeAQOne"] == wln.format_number(float(row["ours"].iloc[0]), 3)
    assert numbers["mcPaperRidgeAQOne"] == wln.format_number(-0.992, 3)
    assert len([name for name in numbers if name.startswith("mcGlmnet") and name.endswith("Diff")]) == 24


def test_cell_counts_add_up_and_the_outside_list_names_each_outside_cell(table):
    numbers = mcn.numbers_for_run("Python", table)
    outside = table[~table["within_tolerance"]]
    assert numbers["mcPythonCellsTotal"] == "24"
    assert numbers["mcPythonCellsOutside"] == str(len(outside))
    assert int(numbers["mcPythonCellsWithin"]) + int(numbers["mcPythonCellsOutside"]) == 24
    assert numbers["mcPythonOutsideList"].count(";") == len(outside) - 1
    assert isinstance(numbers["mcPythonOutsideList"], wln.LatexText)  # contains math, on purpose


def test_the_outside_list_says_none_when_every_cell_is_within(table):
    numbers = mcn.numbers_for_run("Glmnet", table.assign(within_tolerance=True))
    assert numbers["mcGlmnetCellsOutside"] == "0"
    assert numbers["mcGlmnetOutsideList"] == "none"


def test_design_constants_come_from_the_code_that_ran(table):
    constants = mcn.design_constants()
    assert constants["mcSeed"] == str(MC_SEED)
    assert constants["mcNObs"] == "500" and constants["mcNFeatures"] == "300"
    assert constants["mcRSqA"] == r"5\%" and constants["mcRSqC"] == r"50\%"
    assert constants["mcQA"] == "0.2" and constants["mcQB"] == "0.8"


def test_the_numbers_file_is_written_for_the_runs_that_exist_and_passes_the_helper(tmp_path, monkeypatch):
    synthetic_draws(zeros_for=100).to_parquet(tmp_path / "glmnet.parquet")
    monkeypatch.setattr(mcn, "DELTAS_PATHS", {"glmnet": tmp_path / "glmnet.parquet", "python": tmp_path / "missing.parquet"})
    monkeypatch.setattr(mcn, "OUTPUT_FILE", tmp_path / "numbers.tex")
    monkeypatch.setattr(mcn, "ALPHA_STAR_PATH", tmp_path / "no_alpha_star.csv")
    mcn.main()  # write_numbers raises if a name or a value would break the build
    text = (tmp_path / "numbers.tex").read_text(encoding="utf-8")
    assert r"\csname stat@mcSeed\endcsname{32800}" in text
    assert "stat@mcGlmnetCellsTotal" in text
    assert "stat@mcPython" not in text  # the Python run has no draws, so it is skipped


def test_agreement_counts_the_draws_where_both_runs_pick_the_first_lambda_alike():
    glmnet = synthetic_draws(zeros_for=100)
    python = glmnet.copy()
    assert mcn.agreement_numbers(glmnet, python) == {
        "mcDrawsTotal": str(len(glmnet)),
        "mcFirstLambdaAgreement": "100.0",
    }
    flipped = python.index[:30]
    python.loc[flipped, "selected_first_lambda"] = ~python.loc[flipped, "selected_first_lambda"]
    expected = wln.format_number(100 * (1 - 30 / len(glmnet)), 1)
    assert mcn.agreement_numbers(glmnet, python)["mcFirstLambdaAgreement"] == expected


def test_agreement_refuses_runs_that_do_not_have_the_same_draws():
    glmnet = synthetic_draws(zeros_for=100)
    with pytest.raises(ValueError, match="same draws"):
        mcn.agreement_numbers(glmnet, glmnet.iloc[1:])


def test_the_numbers_file_has_the_agreement_only_when_both_runs_exist(tmp_path, monkeypatch):
    draws = synthetic_draws(zeros_for=100)
    draws.to_parquet(tmp_path / "glmnet.parquet")
    draws.to_parquet(tmp_path / "python.parquet")
    monkeypatch.setattr(mcn, "DELTAS_PATHS", {"glmnet": tmp_path / "glmnet.parquet", "python": tmp_path / "python.parquet"})
    monkeypatch.setattr(mcn, "OUTPUT_FILE", tmp_path / "numbers.tex")
    monkeypatch.setattr(mcn, "ALPHA_STAR_PATH", tmp_path / "no_alpha_star.csv")
    mcn.main()
    text = (tmp_path / "numbers.tex").read_text(encoding="utf-8")
    assert "\\csname stat@mcFirstLambdaAgreement\\endcsname{100.0}" in text
    assert "\\csname stat@mcDrawsTotal\\endcsname{6000}" in text


def alpha_star_summary():
    """A summary shaped like alpha_star_diagnostic.csv: alpha* only where it applies."""
    return pd.DataFrame(
        {
            "r2": [0.05, 0.05, 0.50],
            "q": [0.2, 0.8, 0.2],
            "mean": [-0.9, -0.95, -0.3],
            "mean_se": [0.03, 0.0125, 0.003],
            "weak_signal": [True, True, False],
            "alpha_star_realized": [-1.0875, -1.0875, float("nan")],
            "alpha_star_nominal": [-13 / 12, -13 / 12, float("nan")],
        }
    )


def test_alpha_star_numbers_give_the_limit_the_means_and_the_gap_of_panel_a():
    numbers = mcn.alpha_star_numbers(alpha_star_summary())
    assert numbers["mcAlphaStarRealized"] == wln.format_number(-1.0875, 3)
    assert numbers["mcAlphaStarNominal"] == wln.format_number(-13 / 12, 3)
    assert numbers["mcAlphaStarMeanA"] == wln.format_number(-0.9, 3)
    assert numbers["mcAlphaStarMeanC"] == wln.format_number(-0.3, 3)
    assert numbers["mcAlphaStarGapA"] == wln.format_number(0.1875, 2)  # -0.9 - (-1.0875)
    assert numbers["mcAlphaStarGapB"] == wln.format_number(0.1375, 2)  # -0.95 - (-1.0875)
    # The gap in standard errors: 0.1875 / 0.03 = 6.25 and 0.1375 / 0.0125 = 11.
    assert numbers["mcAlphaStarSEsA"] == "6"
    assert numbers["mcAlphaStarSEsB"] == "11"
    assert "mcAlphaStarGapC" not in numbers and "mcAlphaStarSEsC" not in numbers  # no alpha* there


def test_alpha_star_numbers_refuse_a_summary_that_is_not_one_row_per_panel():
    with pytest.raises(ValueError):
        mcn.alpha_star_numbers(alpha_star_summary().iloc[:2])


def test_the_numbers_file_has_the_alpha_star_numbers_only_when_the_csv_exists(tmp_path, monkeypatch):
    synthetic_draws(zeros_for=100).to_parquet(tmp_path / "glmnet.parquet")
    monkeypatch.setattr(mcn, "DELTAS_PATHS", {"glmnet": tmp_path / "glmnet.parquet", "python": tmp_path / "missing.parquet"})
    monkeypatch.setattr(mcn, "OUTPUT_FILE", tmp_path / "numbers.tex")
    monkeypatch.setattr(mcn, "ALPHA_STAR_PATH", tmp_path / "alpha.csv")
    mcn.main()
    assert "stat@mcAlphaStar" not in (tmp_path / "numbers.tex").read_text(encoding="utf-8")
    alpha_star_summary().to_csv(tmp_path / "alpha.csv", index=False)
    mcn.main()  # write_numbers raises if a name or a value would break the build
    text = (tmp_path / "numbers.tex").read_text(encoding="utf-8")
    assert "stat@mcAlphaStarGapB" in text and "stat@mcAlphaStarSEsA" in text
