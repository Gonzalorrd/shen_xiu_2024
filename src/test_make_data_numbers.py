"""Tests for make_data_numbers.py: each group of numbers on small inputs built by hand,
and, where the real data exist, that the report uses only numbers the script writes."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import make_data_numbers as mdn
import test_data_validation as frozen
import validate_data as vd
from test_validate_data import NOISY, _toy_panels

REPORT = Path(__file__).resolve().parents[1] / "reports" / "report.tex"


def test_reconciliation_numbers_count_the_passes_and_name_the_closest_pass():
    monthly_r, monthly_g, annual_r, annual_g = _toy_panels()
    # tbl: corr ~0.9988 against 0.99, the smallest margin among the passes.
    monthly_r["tbl"] = monthly_g["tbl"] + 0.05 * monthly_r[NOISY]
    table = vd.build_table_c1(monthly_r, monthly_g, annual_r, annual_g)
    numbers = mdn.reconciliation_numbers(table)
    n_tested = len(frozen.RECONCILIATION_CORR_MIN) + len(
        frozen.RECONCILIATION_CORR_MIN_ANNUAL_ONLY
    )
    assert numbers["dataReconTested"] == str(n_tested)
    assert numbers["dataReconPassed"] == str(n_tested - 1)  # the noisy series fails
    assert numbers["dataClosestPass"] == "tbl"
    assert numbers["dataClosestPassMin"] == "0.99"
    assert numbers["dataIkCorr"] == "1.000"  # the toy annual panels are identical
    assert "tbl" not in numbers["dataIdenticalSeries"]
    assert NOISY not in numbers["dataIdenticalSeries"]


def test_index_error_is_the_percentage_gap_in_the_recorded_month():
    (month,) = frozen.KNOWN_GOYAL_INDEX_ERRORS
    dates = pd.date_range(month - pd.offsets.MonthEnd(1), periods=3, freq="ME")
    crsp = pd.DataFrame({"spindx": [100.0, 200.0, 300.0]}, index=dates)
    goyal = pd.DataFrame({"Index": [100.0, 195.0, 300.0]}, index=dates)
    numbers = mdn.index_error_numbers(goyal, crsp)
    assert numbers["dataIndexErrorMonth"] == f"{month:%B %Y}"
    assert numbers["dataIndexErrorPct"] == "2.50\\%"


def test_rfree_numbers_pick_the_year_with_the_largest_gap():
    years = pd.date_range("1980-12-31", periods=3, freq="YE")
    panel = pd.DataFrame(
        {"rf": [0.05, 0.12, 0.08], "rf_comp": [0.05, 0.10, 0.081]}, index=years
    )
    numbers = mdn.rfree_numbers(panel)
    assert numbers == {
        "dataRfGapYear": "1981",
        "dataRfGoyalPct": "12.00\\%",
        "dataRfCompPct": "10.00\\%",
    }


def test_update_numbers_count_the_filled_tbill_months_and_find_missing_cpi():
    months = pd.date_range("2024-01-31", "2025-12-31", freq="ME")
    t30ret = pd.Series(0.004, index=months).where(months <= "2024-12-31")
    cpi = pd.Series(np.linspace(300, 320, len(months)), index=months)
    cpi.loc["2025-10-31"] = np.nan
    numbers = mdn.update_numbers(
        t30ret.to_frame("t30ret"), cpi.to_frame("CPIAUCNS"), pd.Timestamp("2025-12-31")
    )
    assert numbers["dataTbillLastMonth"] == "December 2024"
    assert numbers["dataTbillFilledMonths"] == "12"
    assert numbers["dataCpiMissingMonth"] == "October 2025"
    complete = mdn.update_numbers(
        t30ret.to_frame("t30ret"), cpi.fillna(310).to_frame("CPIAUCNS"), months[-1]
    )
    assert complete["dataCpiMissingMonth"] == "none"


def _real_data_or_skip():
    needed = [
        "table_C1.parquet",
        "goyal_monthly.parquet",
        "crsp_treasury_monthly.parquet",
    ]
    missing = [name for name in needed if not (mdn.DATA_DIR / name).exists()]
    if missing:
        pytest.skip(f"{missing} not in DATA_DIR; run `doit` first.")


def test_report_uses_only_numbers_the_script_writes(tmp_path):
    """Every \\stat{data...} in report.tex is written, so none prints as ??."""
    _real_data_or_skip()
    output = tmp_path / "data_numbers.tex"
    mdn.main(output_file=output)
    written = set(
        re.findall(r"stat@(data[A-Za-z]+)", output.read_text(encoding="utf-8"))
    )
    used = set(
        re.findall(r"\\stat\{(data[A-Za-z]+)\}", REPORT.read_text(encoding="utf-8"))
    )
    assert used, "the report's data section prints no generated numbers"
    assert used <= written, (
        f"used in report.tex but not written: {sorted(used - written)}"
    )
