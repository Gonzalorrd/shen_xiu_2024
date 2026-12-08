"""Tests for the extension's exhibits: the hypothesis verdicts, the table and the report numbers.

The verdicts must follow the decision rules committed in the README before any
result existed, so they are tested on gap patterns that hit each branch. The
penalty normalization must use exactly the training windows the forecasts used.
Everything here runs on synthetic inputs, so it runs in CI.
"""

import numpy as np
import pandas as pd
import pytest

import extension_exhibits as ex
import run_extension as rx

# ---------------------------------------------------------------------------
# Pre-registered decision rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gaps, verdict",
    [
        ([0.05, 0.03, 0.02, 0.01], "supported"),  # falls at every step
        ([0.05, 0.06, 0.02, 0.01], "partly supported"),  # annual < monthly only
        ([0.05, 0.05, 0.04, 0.03], "partly supported"),  # a flat step is not a fall
        ([0.01, 0.06, 0.13, 0.15], "not supported"),  # widens
        ([0.02, 0.01, 0.01, 0.02], "not supported"),  # annual = monthly
    ],
)
def test_h2_verdict_follows_the_readme_rule(gaps, verdict):
    assert ex.h2_verdict(gaps) == verdict


def test_h1_holds_where_ridge_leads_and_is_significant_where_dm_rejects():
    gaps = [0.02, 0.01, -0.01, 0.03]
    dm_p = [0.01, 0.20, 0.01, 0.049]
    assert ex.h1_verdict(gaps, dm_p) == (3, 2)  # the negative gap never counts


# ---------------------------------------------------------------------------
# Penalty normalization
# ---------------------------------------------------------------------------


def _annual_panel(seed=0):
    """A contract-shaped annual panel, 1947-1975."""
    dates = pd.date_range("1947-12-31", "1975-12-31", freq="YE", name="date")
    rng = np.random.default_rng(seed)
    panel = pd.DataFrame(
        rng.normal(size=(len(dates), len(rx.EXTENSION_PREDICTORS))),
        index=dates,
        columns=rx.EXTENSION_PREDICTORS,
    )
    panel[rx.TARGET] = rng.normal(0.05, 0.15, len(dates))
    return panel


def test_training_target_sd_uses_the_same_windows_as_the_forecasts():
    panel = _annual_panel()
    sd = ex.training_target_sd(panel, "annual")
    X_lagged, y = rx.design_matrices(panel)
    seen = {}

    def spy(X_train, y_train, origin_number):
        seen[origin_number] = y_train.std()  # numpy: ddof = 0
        return {"ols": rx.fit_ols(X_train, y_train)}

    out = rx.run_expanding_window(X_lagged, y, "1948-12-31", "1965-12-31", "1975-12-31", spy)
    np.testing.assert_allclose(sd.loc[out.index].to_numpy(), [seen[i] for i in range(len(out))])


# ---------------------------------------------------------------------------
# Table C3 and the numbers file
# ---------------------------------------------------------------------------


def _fake_results():
    """Results rows shaped like run_extension.summarize's, for two rungs."""
    rows = []
    for freq, n, pn, gap in [("monthly", 732, 0.07, 0.0166), ("annual", 61, 0.82, 0.1535)]:
        for model, r2 in [("ridge", -0.0139), ("lasso", -0.0313), ("ols", -0.0523)]:
            rows.append({"freq": freq, "model": model, "n_forecasts": n, "n_train_first": 17,
                         "p_over_n_first": pn, "r2oos": r2, "r2oos_boot_lo": r2 - 0.03,
                         "r2oos_boot_hi": r2 + 0.03, "cw_pvalue": 0.095,
                         "last_forecast": pd.Timestamp("2025-12-31")})  # fmt: skip
        rows.append({"freq": freq, "model": "ridge_minus_lasso", "n_forecasts": n,
                     "r2oos": gap, "r2oos_boot_lo": 0.0063, "r2oos_boot_hi": 0.0294,
                     "dm_stat": 2.11, "dm_pvalue": 0.017, "share_seeds_ridge_better": 1.0})  # fmt: skip
    return pd.DataFrame(rows)


def test_table_c3_has_one_booktabs_row_per_frequency_in_percent():
    tex = ex.table_c3_latex(_fake_results())
    body = tex.split(r"\midrule")[1].split(r"\bottomrule")[0].strip().splitlines()
    assert [line.split(" & ")[0] for line in body] == ["Monthly ($h=1$)", "Annual ($h=12$)"]
    assert r"\ensuremath{-}1.39" in body[0]  # Ridge R2 in percent, LaTeX minus sign
    assert "1.66 [0.63, 2.94]" in body[0]  # gap with its 90% band
    assert "2.11 (0.017)" in body[0]  # DM statistic (p-value)
    assert tex.startswith(r"\begin{tabular}") and r"\toprule" in tex


def test_report_numbers_are_valid_latex_names_and_carry_the_verdicts(tmp_path):
    from write_latex_numbers import write_numbers

    yearly = pd.DataFrame({"freq": ["monthly", "annual"], "year": [2000, 2000],
                           "lasso_empty": [0.1, 0.2], "ridge_penalty": [0.5, 1.0]})  # fmt: skip
    diagnostics = pd.DataFrame({"freq": ["monthly", "annual"], "ridge_floor": [0.14, 0.0]})
    numbers = ex.report_numbers(_fake_results(), yearly, diagnostics)
    write_numbers(tmp_path / "n.tex", numbers)  # raises on a name LaTeX would reject
    assert numbers["extHOneHolds"] == "2" and numbers["extHOneSignificant"] == "2"
    assert numbers["extHTwoVerdict"] == "not supported"  # 1.66 -> 15.35 widens
    assert numbers["extRidgeFloorMonthly"] == "14.0"
    assert numbers["extLastForecastYear"] == "2025"


def test_panel_r_numbers_get_their_own_names_so_both_files_load(tmp_path):
    """The report loads both numbers files: Panel R's names must not repeat Panel G's."""
    from write_latex_numbers import write_numbers

    yearly = pd.DataFrame({"freq": ["monthly", "annual"], "year": [2000, 2000],
                           "lasso_empty": [0.1, 0.2], "ridge_penalty": [0.5, 1.0]})  # fmt: skip
    diagnostics = pd.DataFrame({"freq": ["monthly", "annual"], "ridge_floor": [0.14, 0.0]})
    numbers = ex.report_numbers(_fake_results(), yearly, diagnostics)
    panel_g = ex.with_prefix(numbers, ex.panel_prefix("G"))
    panel_r = ex.with_prefix(numbers, ex.panel_prefix("R"))
    assert panel_g == numbers  # Panel G keeps the names Section 5 uses
    assert set(panel_g).isdisjoint(panel_r)
    assert panel_r["extPanelRHTwoVerdict"] == numbers["extHTwoVerdict"]
    write_numbers(tmp_path / "r.tex", panel_r)  # raises on a name LaTeX would reject


def test_interactive_charts_have_one_hoverable_trace_per_series(tmp_path):
    """The ChartBook versions of Figures C3 and C4: valid plotly HTML, every series labelled."""
    import json
    import re

    yearly = pd.DataFrame({"freq": ["monthly", "monthly", "annual", "annual"],
                           "year": [2000, 2001, 2000, 2001], "lasso_empty": [0.1, 0.2, 0.0, 0.3],
                           "ridge_penalty": [0.5, 0.6, 1.0, 1.1]})  # fmt: skip
    ex.chart_c3_html(_fake_results(), tmp_path / "c3.html")
    ex.chart_c4_html(yearly, tmp_path / "c4.html")

    def traces(path):
        html = path.read_text()
        pattern = r'Plotly\.newPlot\(\s*"[^"]+",\s*(\[.*?\]),\s*\{.*?\},\s*\{"responsive"'
        return json.loads(re.search(pattern, html, re.DOTALL)[1])

    c3, c4 = traces(tmp_path / "c3.html"), traces(tmp_path / "c4.html")
    assert [t["name"] for t in c3] == ["Ridge", "Lasso", "Ridge − Lasso"]
    assert len(c4) == 4 and {t["name"] for t in c4} == {"Monthly", "Annual"}  # 2 panels x 2 rungs
    assert all(t.get("hovertemplate") for t in c3 + c4)


# ---------------------------------------------------------------------------
# The verdicts the report states in words (abstract, summary, Section 5, limitations)
# ---------------------------------------------------------------------------


def _generated_numbers(name):
    """{name: value} from a numbers file in OUTPUT_DIR, or skip if it is not built yet."""
    import re

    path = ex.OUTPUT_DIR / name
    if not path.exists():
        pytest.skip(f"{name} not found in OUTPUT_DIR; run `doit` first.")
    pattern = r"\\csname stat@(\w+)\\endcsname\{(.*)\}"
    return dict(re.findall(pattern, path.read_text(encoding="utf-8")))


def _as_float(value):
    return float(value.replace(r"\ensuremath{-}", "-"))


@pytest.mark.parametrize("file, prefix", [("extension_numbers.tex", "ext"),
                                          ("extension_numbers_R.tex", "extPanelR")])  # fmt: skip
def test_the_verdicts_the_report_states_in_words_match_the_numbers(file, prefix):
    """Sentences like "its lead grows" or "neither beats the mean" must follow the results."""
    n = {k.removeprefix(prefix): v for k, v in _generated_numbers(file).items()}
    rungs = n["Rungs"]
    tokens = ["Monthly", "Quarterly", "Semiannual", "Annual"]
    assert n["HOneHolds"] == rungs and n["HOneSignificant"] == rungs  # "at every frequency"
    assert n["HTwoVerdict"] == "not supported"
    assert _as_float(n["GapAnnual"]) > _as_float(n["GapMonthly"])  # "its lead grows"
    assert n["RidgeBeatsMean"] == "0"  # "neither method beats the historical mean"
    for t in tokens:  # "Lasso trails Ridge at all of them"
        assert _as_float(n[f"Lasso{t}"]) < _as_float(n[f"Ridge{t}"])


def test_panel_r_gives_the_same_verdicts_as_panel_g():
    """Section 5 and the limitations say the verdicts are the same on both panels."""
    g = _generated_numbers("extension_numbers.tex")
    r = _generated_numbers("extension_numbers_R.tex")
    for name in ["HOneHolds", "HOneSignificant", "HTwoVerdict", "RidgeBeatsMean"]:
        assert g[f"ext{name}"] == r[f"extPanelR{name}"], name
