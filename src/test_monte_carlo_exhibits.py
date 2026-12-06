"""Test for monte_carlo_exhibits.py: the comparison table against hand-computed values.

Synthetic draws with known quartiles replace the Monte Carlo output, so the test checks
the table logic (quartiles, #Zero from the first-lambda flag, differences, tolerance
flags) and not the simulation.
"""

import numpy as np
import pandas as pd
import pytest

import monte_carlo_exhibits as exhibits
from test_monte_carlo_tolerances import PAPER_TABLE_1


def synthetic_draws(zeros_for):
    """Draws for every panel and method: 1,000 deltas equally spaced in [-1, 1], the
    first ``zeros_for`` of them flagged as draws that picked the first lambda."""
    rows = []
    for (q, r2) in PAPER_TABLE_1:
        for method in exhibits.METHODS:
            deltas = np.linspace(-1, 1, 1000)
            for replication, delta in enumerate(deltas):
                rows.append(
                    {
                        "q": q,
                        "r2": r2,
                        "method": method,
                        "replication": replication,
                        "delta": delta,
                        "selected_first_lambda": replication < zeros_for,
                    }
                )
    return pd.DataFrame(rows)


def test_comparison_table_matches_hand_computed_values_and_flags_gaps():
    table = exhibits.comparison_table(synthetic_draws(zeros_for=100))
    assert len(table) == 3 * 2 * 4  # panels x methods x statistics

    # Quartiles of 1,000 points equally spaced in [-1, 1], by hand: the linear
    # interpolation puts Q1 at position 0.25 * 999 = 249.75 and Q3 at 749.25.
    ridge = table[(table["q"] == 0.2) & (table["r2"] == 0.05) & (table["method"] == "ridge")]
    ours = dict(zip(ridge["statistic"], ridge["ours"]))
    assert ours["Q1"] == pytest.approx(-1 + 2 * 249.75 / 999)
    assert ours["Q2"] == pytest.approx(0.0, abs=1e-12)
    assert ours["Q3"] == pytest.approx(-1 + 2 * 749.25 / 999)
    assert ours["#Zero"] == 100

    # Paper's Ridge #Zero at (0.2, 5%) is 97 with tolerance 28: 100 is within it;
    # Ridge Q1 there is -0.992 and ours is about -0.5, so that cell must be flagged.
    flags = dict(zip(ridge["statistic"], ridge["within_tolerance"]))
    assert flags["#Zero"] is True
    assert flags["Q1"] is False
    gap = dict(zip(ridge["statistic"], ridge["difference"]))
    assert gap["#Zero"] == pytest.approx(100 - 97)
