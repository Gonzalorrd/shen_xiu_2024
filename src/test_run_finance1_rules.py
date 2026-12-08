"""Tests for run_finance1_rules.py: how rule 4 picks the networks and their grid.

The slow runs themselves are checked in finance1_numbers.py: there, the forest
scored with 50 trees must reproduce the main run exactly.
"""

import numpy as np
import pandas as pd
import pytest

import models
import run_finance1_rules as rr


def test_the_wider_grid_contains_table_b2s_points_and_steps_by_half():
    assert (rr.WIDE_LOG_LAMBDAS[0], rr.WIDE_LOG_LAMBDAS[-1]) == (-5.0, 2.0)
    assert np.allclose(np.diff(rr.WIDE_LOG_LAMBDAS), rr.GRID_STEP)
    assert set(models.NN_LOG_LAMBDAS) <= set(rr.WIDE_LOG_LAMBDAS)


def test_only_choices_strictly_below_table_b2s_range_count_as_below():
    choices = pd.DataFrame(
        {"panel": "G", "model": "NN_l1", "log_lambda": [-2.5, -2.0, -2.0, 0.0]}
    )
    assert rr.share_below(choices)[("NN_l1", "G")] == 0.25  # -2 is inside the range


def test_a_network_gets_a_robustness_run_if_ten_percent_fall_below_on_either_panel():
    shares = pd.Series(
        {
            ("NN_l2", "G"): 0.08,
            ("NN_l2", "R"): 0.08,
            ("NN_l1", "G"): 0.09,
            ("NN_l1", "R"): 0.10,
        }
    )
    assert not rr.needs_robustness(shares, "NN_l2")
    assert rr.needs_robustness(shares, "NN_l1")


def test_the_centred_grid_is_table_b2s_moved_to_the_median_choice():
    grid = rr.centred_grid([-3.0, -2.0, -2.0, -1.0, 0.5])  # median -2
    assert grid == (-3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5)
    assert rr.centred_grid([-0.5]) == models.NN_LOG_LAMBDAS  # already centred


def test_a_median_between_two_steps_raises_instead_of_choosing_a_side():
    with pytest.raises(ValueError, match="between two steps"):
        rr.centred_grid([-2.0, -1.5])  # median -1.75
