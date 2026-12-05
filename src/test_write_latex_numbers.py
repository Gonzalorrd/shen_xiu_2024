"""Tests for write_latex_numbers.py: valid commands, strict names, explicit formatting."""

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
        r"\newcommand{\alphaShare}{0.500}",
        r"\newcommand{\negativeQuartile}{\ensuremath{-}0.127}",
        r"\newcommand{\zebraCount}{1000}",
    ]
    assert all(re.fullmatch(r"\\newcommand\{\\[A-Za-z]+\}\{.+\}", line) for line in commands)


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
