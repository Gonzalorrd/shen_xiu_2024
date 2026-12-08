"""Write every in-text number of the report's Data and update section as LaTeX commands.

Reads the panels, Table C1 (``table_C1.parquet`` from validate_data.py) and the raw
inputs in DATA_DIR, and writes ``OUTPUT_DIR / "data_numbers.tex"`` with
write_latex_numbers. The report prints each value with \\stat{name}, so its text stays
true if the data change. Thresholds, the paper's OLS value and the known Goyal error
are imported from the test files where they were frozen.

Command names (letters only, all starting with ``data``):
    dataStartYear, dataEndYear, dataNMonths      the sample of every panel
    dataNMonthlyPredictors, dataNFinanceOnePredictors, dataNGoyalSourced
    dataGoyalLastYear                            last year of Goyal's posted file
    dataCorrMin{Primary,Constructed,Proxy}       Table C1 thresholds (Appendix C.3)
    dataReconTested, dataReconPassed             rebuilt series tested / passing
    dataIkCorr                                   correlation of the ik proxy with Goyal's
    dataClosestPass, ...Corr, ...Min             the passing series nearest its threshold
    dataIdenticalSeries                          series equal to Goyal's in every month
    dataIndexErrorMonth, dataIndexErrorPct       Goyal's recorded Index error vs. CRSP
    dataIndexRtolPct                             the tolerance every other month meets
    dataAnchor{Simple,Log,Glp,GlpRfcomp}         OLS R2oos on Panel G per target
    dataAnchorPaper, dataAnchorTol               the paper's value and our tolerance
    dataAnchorFirstYear, dataAnchorLastYear      forecast years of the anchor
    dataRfGapYear, dataRfGoyalPct, dataRfCompPct the year the two annual Rfree differ most
    dataTbillLastMonth, dataTbillFilledMonths    end of CRSP's 30-day T-bill series
    dataCpiMissingMonth                          CPI month that was never published

From the project root:  python src/make_data_numbers.py
"""

from pathlib import Path

import pandas as pd

import build_predictors as bp
import test_build_predictors as anchor
import test_data_validation as frozen
import validate_data
from settings import config
from write_latex_numbers import format_number, format_percent, latex_text, write_numbers

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))
OUTPUT_FILE = OUTPUT_DIR / "data_numbers.tex"

# Targets in the order Finance 1 tried them (report, Section "Targets").
ANCHOR_TARGETS = {
    "dataAnchorSimple": "eq_prem",  # simple premium, pre-registered in B.8
    "dataAnchorLog": "eq_prem_log_rfcomp",  # log premium, chosen by the anchor
    "dataAnchorGlp": bp.FINANCE1_TARGET,  # GLP's premium (footnote 16)
    "dataAnchorGlpRfcomp": bp.FINANCE1_TARGET_RFCOMP,  # same, compounded rf
}


def _month(timestamp):
    """'December 2024' for running text."""
    return latex_text(f"{timestamp:%B %Y}")


def sample_numbers(panel, goyal_monthly):
    """Sample of the panels and the end of Goyal's posted file."""
    return {
        "dataStartYear": format_number(panel.index.min().year, 0),
        "dataEndYear": format_number(panel.index.max().year, 0),
        "dataNMonths": format_number(len(panel), 0),
        "dataNMonthlyPredictors": format_number(len(bp.MONTHLY_PREDICTORS), 0),
        "dataNFinanceOnePredictors": format_number(len(bp.FINANCE1_PREDICTORS), 0),
        "dataNGoyalSourced": format_number(len(bp.GOYAL_SOURCED), 0),
        "dataGoyalLastYear": format_number(
            goyal_monthly["Index"].last_valid_index().year, 0
        ),
    }


def reconciliation_numbers(table):
    """Counts and highlights of Table C1."""
    tested = table[table["result"].isin(["PASS", "FAIL"])]
    passed = tested[tested["result"] == "PASS"]
    closest = passed.loc[(passed["corr"] - passed["threshold"]).idxmin()]
    identical = tested.loc[tested["max_abs_gap"] == 0, "series"].tolist()
    ik = tested.set_index("series").loc["ik"]
    return {
        "dataCorrMinPrimary": format_number(frozen.CORR_MIN_PRIMARY, 2),
        "dataCorrMinConstructed": format_number(frozen.CORR_MIN_CONSTRUCTED, 2),
        "dataCorrMinProxy": format_number(frozen.CORR_MIN_PROXY, 2),
        "dataReconTested": format_number(len(tested), 0),
        "dataReconPassed": format_number(len(passed), 0),
        "dataIkCorr": format_number(ik["corr"], 3),
        "dataClosestPass": latex_text(closest["series"]),
        "dataClosestPassCorr": format_number(closest["corr"], 3),
        "dataClosestPassMin": format_number(closest["threshold"], 2),
        "dataIdenticalSeries": latex_text(
            validate_data._join(identical) if identical else "none"
        ),
    }


def index_error_numbers(goyal_monthly, crsp_monthly):
    """Goyal's recorded Index error, as a percentage gap from CRSP's S&P 500 level."""
    (month,) = sorted(frozen.KNOWN_GOYAL_INDEX_ERRORS)
    gap = goyal_monthly.loc[month, "Index"] / crsp_monthly.loc[month, "spindx"] - 1
    return {
        "dataIndexErrorMonth": _month(month),
        "dataIndexErrorPct": format_percent(abs(gap), 2),
        "dataIndexRtolPct": format_percent(frozen.GOYAL_INDEX_VS_CRSP_RTOL, 2),
    }


def anchor_numbers(finance1_g):
    """OLS anchor (Appendix B.6(1)) on Panel G for each target Finance 1 tried."""
    numbers = {
        name: format_number(
            anchor.expanding_window_ols_r2oos(
                finance1_g, target, bp.FINANCE1_PREDICTORS
            ),
            2,
        )
        for name, target in ANCHOR_TARGETS.items()
    }
    numbers["dataAnchorPaper"] = format_number(anchor.PAPER_OLS_R2OOS, 2)
    numbers["dataAnchorTol"] = format_number(anchor.OLS_ANCHOR_TOL, 0)
    numbers["dataAnchorFirstYear"] = format_number(anchor.FIRST_FORECAST_YEAR, 0)
    numbers["dataAnchorLastYear"] = format_number(anchor.LAST_FORECAST_YEAR, 0)
    return numbers


def rfree_numbers(finance1_g):
    """The year in which Goyal's annual Rfree and the compounded monthly rate differ most."""
    gap = (finance1_g["rf"] - finance1_g["rf_comp"]).abs()
    year = gap.idxmax()
    return {
        "dataRfGapYear": format_number(year.year, 0),
        "dataRfGoyalPct": format_percent(finance1_g.loc[year, "rf"], 2),
        "dataRfCompPct": format_percent(finance1_g.loc[year, "rf_comp"], 2),
    }


def update_numbers(treasury_monthly, fred_monthly, end_date):
    """Where the primary sources stop short of END_DATE in the update year."""
    last_tbill = treasury_monthly["t30ret"].last_valid_index()
    filled = pd.date_range(last_tbill, end_date, freq="ME")[1:]
    cpi = fred_monthly["CPIAUCNS"].loc[:end_date]
    missing = cpi.index[cpi.isna() & (cpi.index >= cpi.first_valid_index())]
    return {
        "dataTbillLastMonth": _month(last_tbill),
        "dataTbillFilledMonths": format_number(len(filled), 0),
        "dataCpiMissingMonth": latex_text(
            validate_data._join([f"{m:%B %Y}" for m in missing])
            if len(missing)
            else "none"
        ),
    }


def data_numbers(data_dir=DATA_DIR):
    """Every command of the Data and update section, from the files in ``data_dir``."""
    data_dir = Path(data_dir)
    read = lambda name: pd.read_parquet(data_dir / name)  # noqa: E731
    goyal_monthly = read("goyal_monthly.parquet")
    finance1_g = bp.load_finance1_panel("G", data_dir)
    return {
        **sample_numbers(bp.load_panel("R", "monthly", data_dir), goyal_monthly),
        **reconciliation_numbers(read("table_C1.parquet")),
        **index_error_numbers(goyal_monthly, read("crsp_sp500_monthly.parquet")),
        **anchor_numbers(finance1_g),
        **rfree_numbers(finance1_g),
        **update_numbers(
            read("crsp_treasury_monthly.parquet"),
            read("fred_monthly.parquet"),
            bp.END_DATE,
        ),
    }


def main(data_dir=DATA_DIR, output_file=OUTPUT_FILE):
    numbers = data_numbers(data_dir)
    write_numbers(output_file, numbers)
    print(f"wrote {len(numbers)} commands to {output_file}")


if __name__ == "__main__":
    main()
