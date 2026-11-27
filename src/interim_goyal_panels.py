"""Interim data for the extension: frequency panels built straight from Goyal's online workbook.

The data workstream (``pull_goyal.py``, ``aggregate.py``, ``build_predictors.py``)
builds the project's tidy panels and is under review in its own pull requests.
Until it is merged, the extension reads the same source, Goyal's posted
workbook, through this module, so the two workstreams can be reviewed
and merged independently.

This module reproduces the panel contract of ``build_predictors.py`` for the
columns the extension uses, with the same names, timing and units:

- one row per period end (month-ends; quarters end Mar/Jun/Sep/Dec; half-years
  Jun/Dec; years Dec 31) from START_DATE to END_DATE, no gaps or missing values;
- row t holds the predictors observed at the end of t and the return earned
  during t; predictors are not lagged;
- the 14 monthly Welch-Goyal predictors, ``infl_pit`` (monthly inflation lagged
  one month for the CPI release, then compounded), and the target columns
  ``ret``, ``rf_comp`` and ``TARGET = eq_prem_log_rfcomp``.

Aggregation from the Monthly sheet follows ``aggregate.py``: end-of-period
values for Index, D12, E12, b/m, tbl, AAA, BAA, lty and ntis; compounding for
returns and inflation; summing for svar. ``test_extension.py`` checks that these
panels equal the data workstream's Panel G wherever both exist. When the data
pull requests are merged, ``run_extension.py`` switches to
``build_predictors.load_panel`` and this file is deleted.
"""

import io
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from settings import config

DATA_DIR = Path(config("DATA_DIR"))
START_DATE = pd.Timestamp(config("START_DATE"))
END_DATE = pd.Timestamp(config("END_DATE"))

# Google Sheets export link for Goyal's "Updated data (up to 2025)" workbook,
# the same file pull_goyal.py downloads.
GOYAL_WORKBOOK_URL = (
    "https://docs.google.com/spreadsheets/d/1qwpl2R_DNujpU5YUkk8lacP1tTeMb9iJ/export?format=xlsx"
)
MONTHLY_SHEET_FILE = "interim_goyal_monthly.parquet"

FREQUENCIES = {"monthly": 1, "quarterly": 3, "semiannual": 6, "annual": 12}
MONTHLY_PREDICTORS = [
    "d/p", "d/y", "e/p", "d/e", "svar", "b/m", "ntis",
    "tbl", "lty", "ltr", "tms", "dfy", "dfr", "infl",
]  # fmt: skip
TARGET = "eq_prem_log_rfcomp"
PANEL_COLUMNS = MONTHLY_PREDICTORS + ["infl_pit", "ret", "rf_comp", TARGET]

END_OF_PERIOD = ["Index", "D12", "E12", "b/m", "tbl", "AAA", "BAA", "lty", "ntis"]
COMPOUND = ["CRSP_SPvw", "ltr", "corpr", "infl", "infl_pit", "Rfree"]
SUM = ["svar"]


def download_monthly_sheet(url=GOYAL_WORKBOOK_URL, timeout=120):
    """Download Goyal's workbook and return its Monthly sheet with a month-end ``date`` index.

    Numbers stored as text with thousands separators (``"6,845.50"``) and
    "NaN" strings are converted to floats.
    """
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    if not response.content.startswith(b"PK"):  # .xlsx files are zip archives
        raise ValueError(f"Expected an .xlsx workbook from {url}; has the link changed?")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Cannot parse header or footer")
        raw = pd.read_excel(io.BytesIO(response.content), sheet_name="Monthly")
    raw = raw.dropna(how="all")
    return parse_monthly_sheet(raw)


def parse_monthly_sheet(raw):
    """Clean the raw Monthly sheet: numeric columns and a month-end ``date`` index.

    >>> raw = pd.DataFrame({"yyyymm": [202511, 202512], "Index": ["6,845.50", "NaN"]})
    >>> parse_monthly_sheet(raw)["Index"].tolist()
    [6845.5, nan]
    >>> parse_monthly_sheet(raw).index[-1].date().isoformat()
    '2025-12-31'
    """
    dates = pd.to_datetime(raw["yyyymm"].astype(int).astype(str), format="%Y%m")
    values = raw.drop(columns="yyyymm").apply(
        lambda c: pd.to_numeric(
            c.astype("string").str.replace(",", "", regex=False).replace("NaN", pd.NA)
        ).astype(float)
    )
    values.index = pd.DatetimeIndex(dates + pd.offsets.MonthEnd(0), name="date")
    return values


def aggregate_to_k_months(monthly, k):
    """Aggregate monthly inputs to calendar-aligned k-month periods (complete periods only)."""
    monthly = monthly.reindex(pd.date_range(monthly.index.min(), monthly.index.max(), freq="ME"))
    end_month = ((monthly.index.month - 1) // k + 1) * k
    keys = pd.DatetimeIndex(
        pd.to_datetime(pd.DataFrame({"year": monthly.index.year, "month": end_month, "day": 1}))
        + pd.offsets.MonthEnd(0),
        name="date",
    )
    grouped = monthly.groupby(keys)
    complete = grouped.size()[lambda n: n == k].index
    if k == 1:
        return monthly.rename_axis("date").reindex(complete)
    period_end_rows = monthly.loc[monthly.index.month % k == 0, END_OF_PERIOD]  # never filled
    out = pd.concat(
        [
            period_end_rows.rename_axis("date"),
            (1 + monthly[COMPOUND]).groupby(keys).prod(min_count=k) - 1,
            monthly[SUM].groupby(keys).sum(min_count=k),
        ],
        axis=1,
    )
    return out.reindex(complete)


def build_frequency_panel(monthly_sheet, freq, start=START_DATE, end=END_DATE):
    """The extension's panel at one frequency, cut to [start, end] and checked for gaps."""
    k = FREQUENCIES[freq]
    monthly = monthly_sheet.copy()
    monthly["infl_pit"] = monthly["infl"].shift(1)  # CPI for month t is published in t+1
    x = aggregate_to_k_months(monthly, k)
    log_d12, log_e12, price = np.log(x["D12"]), np.log(x["E12"]), x["Index"]
    panel = pd.DataFrame(
        {
            "d/p": log_d12 - np.log(price),
            "d/y": log_d12 - np.log(price.shift(1)),
            "e/p": log_e12 - np.log(price),
            "d/e": log_d12 - log_e12,
            "svar": x["svar"],
            "b/m": x["b/m"],
            "ntis": x["ntis"],
            "tbl": x["tbl"],
            "lty": x["lty"],
            "ltr": x["ltr"],
            "tms": x["lty"] - x["tbl"],
            "dfy": x["BAA"] - x["AAA"],
            "dfr": x["corpr"] - x["ltr"],
            "infl": x["infl"],
            "infl_pit": x["infl_pit"],
            "ret": x["CRSP_SPvw"],
            "rf_comp": x["Rfree"],
            TARGET: np.log1p(x["CRSP_SPvw"]) - np.log1p(x["Rfree"]),
        }
    ).loc[start:end]

    month_ends = pd.date_range(start, end, freq="ME")
    if not panel.index.equals(month_ends[month_ends.month % k == 0]):
        raise ValueError(f"The {freq} panel does not cover every period from {start} to {end}.")
    if panel.isna().any().any():
        raise ValueError(f"The {freq} panel has missing values: {panel.isna().sum().to_dict()}")
    return panel


def panel_path(freq, data_dir=DATA_DIR):
    """Where the interim panel for one frequency is saved."""
    return Path(data_dir) / f"interim_panel_G_{freq}.parquet"


def load_panel(panel="G", freq="monthly", data_dir=DATA_DIR):
    """Load one interim frequency panel; same call as ``build_predictors.load_panel``."""
    if panel != "G":
        raise ValueError("The interim data cover Goyal's workbook (Panel G) only.")
    return pd.read_parquet(panel_path(freq, data_dir))


def main():
    """Download the workbook and save the Monthly sheet and the four frequency panels."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    monthly = download_monthly_sheet()
    monthly.to_parquet(DATA_DIR / MONTHLY_SHEET_FILE)
    for freq in FREQUENCIES:
        panel = build_frequency_panel(monthly, freq)
        panel.to_parquet(panel_path(freq))
        print(f"{freq}: {len(panel)} rows, {panel.index.min().date()} to {panel.index.max().date()}")


if __name__ == "__main__":
    main()
