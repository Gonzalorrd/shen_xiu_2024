"""Tests for write_latex_numbers.py: hidden macro names, strict names and values, explicit formatting."""

import re

import pytest

import write_latex_numbers as wln


def test_written_file_has_one_valid_newcommand_per_number(tmp_path):
    path = wln.write_numbers(
        tmp_path / "numbers.tex",
        {
            "zebraCount": wln.format_number(1000, 0),
            "alphaShare": wln.format_number(0.5, 3),
            "negativeQuartile": wln.format_number(-0.127, 3),
        },
    )
    lines = path.read_text().splitlines()
    commands = [line for line in lines if not line.startswith("%")]
    # Sorted by name, one line per command, exact LaTeX syntax.
    assert commands == [
        r"\expandafter\newcommand\csname stat@alphaShare\endcsname{0.500}",
        r"\expandafter\newcommand\csname stat@negativeQuartile\endcsname{\ensuremath{-}0.127}",
        r"\expandafter\newcommand\csname stat@zebraCount\endcsname{1000}",
    ]
    # Names live under stat@, so {"delta": ...} cannot clash with the LaTeX \delta.
    assert all(re.fullmatch(r"\\expandafter\\newcommand\\csname stat@[A-Za-z]+\\endcsname\{.+\}", line) for line in commands)


def test_output_is_identical_when_the_numbers_are_the_same(tmp_path):
    numbers = {"bValue": "2", "aValue": "1"}
    first = wln.write_numbers(tmp_path / "one.tex", numbers).read_text()
    second = wln.write_numbers(tmp_path / "two.tex", dict(reversed(list(numbers.items())))).read_text()
    assert first == second


@pytest.mark.parametrize("bad_name", ["has space", "with_underscore", "digit1", "", "a-b"])
def test_names_latex_would_reject_fail_here(tmp_path, bad_name):
    with pytest.raises(ValueError, match="valid LaTeX command name"):
        wln.write_numbers(tmp_path / "x.tex", {bad_name: "1"})


def test_unformatted_numbers_are_rejected(tmp_path):
    """A raw float would be written with implicit rounding, so it is refused."""
    with pytest.raises(TypeError, match="format_number"):
        wln.write_numbers(tmp_path / "x.tex", {"someValue": 0.123456789})


@pytest.mark.parametrize(
    "value, decimals, expected",
    [
        (3.14159, 2, "3.14"),
        (1000, 0, "1000"),
        (-0.0004, 3, "0.000"),  # rounds to zero: no misleading minus sign
        (-2.5, 1, r"\ensuremath{-}2.5"),
    ],
)
def test_format_number_uses_the_requested_decimals_and_signs_correctly(value, decimals, expected):
    assert wln.format_number(value, decimals) == expected


@pytest.mark.parametrize("bad_value", ["5%", "#", "a & b", "snake_case", "1,000", "nan", "", "1e-5"])
def test_values_that_break_the_build_or_print_wrongly_are_rejected(tmp_path, bad_value):
    with pytest.raises(ValueError, match="use format_number"):
        wln.write_numbers(tmp_path / "x.tex", {"someValue": bad_value})


def test_plain_words_are_accepted_for_verdicts(tmp_path):
    path = wln.write_numbers(tmp_path / "x.tex", {"verdict": "not supported"})
    assert r"{not supported}" in path.read_text()


def test_deliberate_latex_must_be_wrapped_and_is_then_written_as_is(tmp_path):
    with pytest.raises(ValueError):
        wln.write_numbers(tmp_path / "x.tex", {"share": r"5\%"})
    path = wln.write_numbers(
        tmp_path / "x.tex",
        {"share": wln.format_percent(0.05), "sentence": wln.latex_text(r"$R^2 = 5\%$")},
    )
    text = path.read_text()
    assert r"\csname stat@share\endcsname{5\%}" in text
    assert r"\csname stat@sentence\endcsname{$R^2 = 5\%$}" in text


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_format_number_refuses_values_that_are_not_finite(value):
    with pytest.raises(ValueError, match="non-finite"):
        wln.format_number(value, 2)


def test_non_ascii_text_is_written_as_utf8(tmp_path):
    """A Windows default encoding would raise on a Unicode minus sign."""
    path = wln.write_numbers(tmp_path / "x.tex", {"minus": wln.latex_text("\u22121")})
    assert "\u22121" in path.read_text(encoding="utf-8")
