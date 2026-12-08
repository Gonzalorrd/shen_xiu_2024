"""Unit tests for validate_data.py (Table C1 and Figure C1) on toy panels."""

import numpy as np
import pandas as pd
import pytest

import build_predictors as bp
import validate_data as vd
from test_data_validation import (
    RECONCILIATION_CORR_MIN,
    RECONCILIATION_CORR_MIN_ANNUAL_ONLY,
)

MONTHS = pd.date_range("2000-01-31", periods=120, freq="ME", name="date")
YEARS = pd.date_range("2000-12-31", periods=10, freq="YE", name="date")
NOISY = "ntis"  # the one series the toy Panel R gets wrong


def _toy_panels():
    """Panel G with random series; Panel R equal to G except one noisy series."""
    rng = np.random.default_rng(0)
    monthly_columns = sorted(set(RECONCILIATION_CORR_MIN) | set(bp.MONTHLY_PREDICTORS))
    monthly_g = pd.DataFrame(
        rng.standard_normal((len(MONTHS), len(monthly_columns))),
        index=MONTHS,
        columns=monthly_columns,
    )
    monthly_r = monthly_g.copy()
    monthly_r[NOISY] = rng.standard_normal(len(MONTHS))
    annual_columns = ["ik", "eqis", "b/m", "dfr"]
    annual_g = pd.DataFrame(
        rng.standard_normal((len(YEARS), len(annual_columns))),
        index=YEARS,
        columns=annual_columns,
    )
    annual_r = annual_g.copy()
    return monthly_r, monthly_g, annual_r, annual_g


def test_reconcile_reports_correlation_gaps_and_the_date_of_the_largest_gap():
    goyal = pd.Series([1.0, 2.0, 3.0, 4.0], index=MONTHS[:4])
    rebuilt = goyal + pd.Series([0.0, 0.1, -0.3, 0.0], index=MONTHS[:4])
    stats = vd.reconcile(rebuilt, goyal)
    assert stats["n"] == 4
    assert stats["corr"] == pytest.approx(rebuilt.corr(goyal))
    assert stats["mean_abs_gap"] == pytest.approx(0.1)
    assert stats["max_abs_gap"] == pytest.approx(0.3)
    assert stats["date_max_gap"] == MONTHS[2]


def test_reconcile_gives_no_date_when_the_series_are_identical():
    goyal = pd.Series([1.0, 2.0, 3.0], index=MONTHS[:3])
    stats = vd.reconcile(goyal.copy(), goyal)
    assert stats["max_abs_gap"] == 0
    assert pd.isna(stats["date_max_gap"])


def test_reconcile_uses_only_common_dates_and_refuses_no_overlap():
    goyal = pd.Series([1.0, 2.0, np.nan], index=MONTHS[:3], name="x")
    rebuilt = pd.Series([1.0, 2.0, 5.0], index=MONTHS[:3], name="x")
    assert vd.reconcile(rebuilt, goyal)["n"] == 2
    with pytest.raises(ValueError):
        vd.reconcile(rebuilt, goyal.iloc[2:])


def test_every_tested_series_has_a_source_and_a_threshold_class():
    """A series added to the frozen thresholds must also get a row description here."""
    tested = set(RECONCILIATION_CORR_MIN) | set(RECONCILIATION_CORR_MIN_ANNUAL_ONLY)
    assert set(vd.SERIES_SOURCES) == tested
    thresholds = {**RECONCILIATION_CORR_MIN, **RECONCILIATION_CORR_MIN_ANNUAL_ONLY}
    assert set(thresholds.values()) <= set(vd.THRESHOLD_CLASSES)


def test_table_c1_has_one_row_per_series_and_applies_the_frozen_thresholds():
    table = vd.build_table_c1(*_toy_panels())
    tested = {**RECONCILIATION_CORR_MIN, **RECONCILIATION_CORR_MIN_ANNUAL_ONLY}
    assert list(table.columns) == vd.TABLE_COLUMNS
    assert sorted(table["series"]) == sorted(list(tested) + bp.GOYAL_SOURCED)
    rows = table.set_index("series")
    for series, threshold in tested.items():
        assert rows.loc[series, "threshold"] == threshold
        expected = "FAIL" if series == NOISY else "PASS"
        assert rows.loc[series, "result"] == expected, series
    assert rows.loc["ik", "frequency"] == "annual"
    for series in bp.GOYAL_SOURCED:
        assert rows.loc[series, "result"] == "from Goyal"
        assert pd.isna(rows.loc[series, "corr"])


def test_table_caption_names_the_failures_and_counts_the_passes():
    monthly_r, monthly_g, annual_r, annual_g = _toy_panels()
    # corr ~0.9988 against 0.99: a smaller margin than the identical series (0.01).
    monthly_r["tbl"] = monthly_g["tbl"] + 0.05 * monthly_r[NOISY]
    table = vd.build_table_c1(monthly_r, monthly_g, annual_r, annual_g)
    caption = vd.table_c1_caption(table, MONTHS[0], MONTHS[-1])
    n_tested = len(RECONCILIATION_CORR_MIN) + len(RECONCILIATION_CORR_MIN_ANNUAL_ONLY)
    assert f"{n_tested - 1} of {n_tested} rebuilt series pass" in caption
    assert f"Failing: {NOISY} (" in caption
    assert "The closest pass is tbl" in caption
    assert vd.FINANCE1_SECTION_TEXT in caption
    assert "\\" not in caption  # plain text: the data notebook prints it as is
    assert "Appendix" not in caption  # the report's appendices are not the plan's


def test_latex_table_is_sized_for_the_report_and_needs_no_extra_package():
    """With Source the table is wider than the report's text width, and the report
    loads no booktabs, so the LaTeX version drops Source and Class (both stay in the
    parquet) and uses \\hline. Text-mode | and < print as other glyphs in pdfLaTeX."""
    table = vd.build_table_c1(*_toy_panels())
    latex = vd.table_c1_latex(table, vd.table_c1_caption(table, MONTHS[0], MONTHS[-1]))
    header = next(line for line in latex.splitlines() if line.startswith("Series &"))
    n_columns = len(vd.TABLE_COLUMNS) - len(vd.LATEX_DROPPED_COLUMNS)
    assert header.count("&") == n_columns - 1
    assert "Source" not in header and "Class" not in header
    assert set(vd.LATEX_DROPPED_COLUMNS) <= set(table.columns)  # still in the parquet
    assert not any(rule in latex for rule in ("\\toprule", "\\midrule", "\\bottomrule"))
    assert "Mean $|$gap$|$" in header
    assert "$<$" in latex and " < " not in latex  # the failing ntis row in the caption
    assert vd.FINANCE1_SECTION_REF in latex and vd.FINANCE1_SECTION_TEXT not in latex
    assert f"& {len(MONTHS)} &" in latex and f"{len(MONTHS)}.0" not in latex


def test_figure_data_holds_both_panels_and_their_difference():
    monthly_r, monthly_g, _, _ = _toy_panels()
    data = vd.figure_c1_data(monthly_r, monthly_g)
    assert set(data["series"]) == set(vd.FIGURE_SERIES)
    assert len(data) == len(vd.FIGURE_SERIES) * len(MONTHS)
    np.testing.assert_allclose(data["difference"], data["panel_R"] - data["panel_G"])


def test_main_writes_every_exhibit(tmp_path):
    monthly_r, monthly_g, annual_r, annual_g = _toy_panels()
    monthly_r.to_parquet(tmp_path / bp.panel_file_name("R", "monthly"))
    monthly_g.to_parquet(tmp_path / bp.panel_file_name("G", "monthly"))
    annual_r.to_parquet(tmp_path / bp.finance1_file_name("R"))
    annual_g.to_parquet(tmp_path / bp.finance1_file_name("G"))
    vd.main(data_dir=tmp_path, output_dir=tmp_path)
    for name in vd.DATA_OUTPUTS + vd.REPORT_OUTPUTS:
        assert (tmp_path / name).stat().st_size > 0, name
    assert "\\caption{" in (tmp_path / "table_C1.tex").read_text(encoding="utf-8")
