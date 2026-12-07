"""Extension (design B): Ridge vs. Lasso along a frequency ladder of the equity premium.

Question
--------
Shen and Xiu's theory says the winner between shrinkage (Ridge) and selection
(Lasso) depends on signal strength, but their equity-premium evidence (Table 2,
Finance 1) uses one frequency. We rerun the comparison at monthly, quarterly,
semi-annual and annual frequency (h = 1, 3, 6, 12 months). Moving up the ladder
raises the signal per period and moves the problem along the paper's p/n axis
(p = 14 predictors; n = 204, 68, 34, 17 in the first window).

Pre-registered hypotheses (README, Extension): H1, Ridge beats Lasso at every
frequency; H2, Ridge's advantage narrows as the frequency gets coarser.

Design (README, Extension; issues brief, Section 5)
---------------------------------------------------
- Data: ``panel_{P}_{freq}.parquet`` from ``build_predictors.py``: Panel G
  (Goyal's workbook) or Panel R (rebuilt from primary sources), through the
  same code. The target is
  ``TARGET`` (log premium on compounded T-bills). The predictors are the 14
  monthly predictors, with ``infl_pit`` in place of ``infl`` so that every
  forecast uses only inflation published by the forecast date.
- One-step-ahead forecasts: to forecast period t, fit y_s on x_{s-1} for every
  period s from the first period ending in 1948 up to t-1, then forecast y_t
  from x_{t-1}. Targets never overlap, so there is no purging, no embargo and no
  long HAC lag; the paper's random 10-fold CV applies as published.
- Every model is refit and retuned at every forecast origin; forecasts run from
  the first period ending in 1965 through END_DATE.
- Models: Ridge and Lasso (glmnet-style, lambda.min by 10-fold CV, with the same
  folds for both at each origin), OLS, and the prevailing-mean benchmark.
- Seeds: the CV folds are random, so each rung is run under ``N_SEEDS`` seeds
  derived from ``EXTENSION_SEED``. Headline numbers are medians across seeds,
  the reporting rule of the Finance 1 replication (Appendix B.6).

Outputs (in OUTPUT_DIR)
-----------------------
- ``extension_forecasts_{P}.parquet``: one row per (frequency, seed, forecast date).
- ``extension_results_{P}.parquet``: one row per (frequency, model): R2oos
  (median across seeds, seed range, block-bootstrap band), Clark-West against
  the benchmark, and for Ridge vs. Lasso the Diebold-Mariano (HLN) test.
- ``extension_diagnostics_{P}.parquet``: one row per (frequency, forecast date):
  Lasso's active-set size, whether it selected nothing, both lambda-hats, and
  whether Ridge's lambda-hat sits at the bottom of the grid (medians or shares
  across seeds).

Run ``python src/run_extension.py`` (Panel G) or ``python src/run_extension.py R``.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import interim_contracts as ic
from build_predictors import FREQUENCIES, MONTHLY_PREDICTORS, PANELS, TARGET, load_panel
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
END_DATE = pd.Timestamp(config("END_DATE"))

FIRST_TRAIN_YEAR = 1948  # first target year in Finance 1 (Appendix B.2)
FIRST_FORECAST_YEAR = 1965  # first out-of-sample year in Finance 1 (Appendix B.3)
EXTENSION_PREDICTORS = [("infl_pit" if c == "infl" else c) for c in MONTHLY_PREDICTORS]
MODELS = ["ridge", "lasso", "ols"]
EXTENSION_SEED = 32800
N_SEEDS = 20
N_BOOT = 2000
SIGNIFICANCE = 0.05


def rung_dates(freq, last_forecast=END_DATE):
    """First training period, first forecast period and last forecast period of a rung.

    Each is the first (or last) period END falling in the stated year, so the
    rungs cover the same calendar span as Finance 1.

    >>> [d.date().isoformat() for d in rung_dates("quarterly", pd.Timestamp("2025-12-31"))]
    ['1948-03-31', '1965-03-31', '2025-12-31']
    """
    months = FREQUENCIES[freq]
    first_train = pd.Timestamp(f"{FIRST_TRAIN_YEAR}-01-01") + pd.offsets.MonthEnd(months)
    first_forecast = pd.Timestamp(f"{FIRST_FORECAST_YEAR}-01-01") + pd.offsets.MonthEnd(months)
    return first_train, first_forecast, pd.Timestamp(last_forecast)


def design_matrices(panel):
    """Lagged predictors (row t holds x_{t-1}) and the target, per the panel contract."""
    return panel[EXTENSION_PREDICTORS].shift(1), panel[TARGET]


def origin_rng(seed_number, freq, origin_number):
    """Generator for one (seed, rung, origin): fixed by EXTENSION_SEED, independent of workers."""
    return np.random.default_rng(
        [EXTENSION_SEED, seed_number, FREQUENCIES[freq], origin_number]
    )


def make_fit_models(seed_number, freq):
    """Model-fitting callback for ``run_expanding_window``: Ridge and Lasso share the folds."""

    def fit_models(X_train, y_train, origin_number):
        folds = ic.random_folds(len(y_train), rng=origin_rng(seed_number, freq, origin_number))
        return {
            "ridge": ic.fit_cv(X_train, y_train, "ridge", folds=folds),
            "lasso": ic.fit_cv(X_train, y_train, "lasso", folds=folds),
            "ols": ic.fit_ols(X_train, y_train),
        }

    return fit_models


def forecast_rung(panel, freq, seed_number, last_forecast=END_DATE):
    """Expanding-window one-step-ahead forecasts for one rung and one seed."""
    X_lagged, y = design_matrices(panel)
    first_train, first_forecast, last = rung_dates(freq, last_forecast)
    out = ic.run_expanding_window(
        X_lagged, y, first_train, first_forecast, last, make_fit_models(seed_number, freq)
    )
    out.insert(0, "seed", seed_number)
    out.insert(0, "freq", freq)
    return out.reset_index()


def run_all_forecasts(panel_name="G", freqs=tuple(FREQUENCIES), n_seeds=N_SEEDS, n_jobs=-1):
    """Forecasts for every (rung, seed), in parallel; results do not depend on n_jobs."""
    panels = {f: load_panel(panel_name, f) for f in freqs}
    jobs = [(f, s) for f in freqs for s in range(n_seeds)]
    parts = Parallel(n_jobs=n_jobs)(delayed(forecast_rung)(panels[f], f, s) for f, s in jobs)
    return pd.concat(parts, ignore_index=True)


def block_length(T):
    """Moving-block length for the bootstrap: ceil(T^(1/3)), at least 2."""
    return max(2, int(np.ceil(T ** (1 / 3))))


def _wide(fc, column):
    """Pivot a forecast column to (date x seed)."""
    return fc.pivot(index="date", columns="seed", values=column).sort_index()


def summarize_rung(fc, freq, n_boot=N_BOOT):
    """Results rows for one rung: R2oos, bootstrap band, Clark-West, and DM for Ridge vs. Lasso."""
    fc = fc[fc["freq"] == freq]
    y = _wide(fc, "y").iloc[:, 0].to_numpy()
    bench = _wide(fc, "benchmark").iloc[:, 0].to_numpy()
    T = len(y)
    n_train = _wide(fc, "n_train").iloc[:, 0].to_numpy()
    p = len(EXTENSION_PREDICTORS)
    boot_idx = ic.moving_block_bootstrap_indices(
        T, block_length(T), n_boot, rng=[EXTENSION_SEED, FREQUENCIES[freq]]
    )

    def r2_by_seed(yhat, idx=slice(None)):
        """R2oos for every seed column of yhat (T x S), optionally on resampled rows."""
        yy, bb, hh = y[idx], bench[idx], yhat[idx]
        return 1 - ((yy[..., None] - hh) ** 2).sum(-2) / ((yy - bb) ** 2).sum(-1)[..., None]

    def boot_median(stat, chunk=100):
        """Median across seeds of stat(idx) for each bootstrap draw, in chunks to bound memory."""
        parts = [stat(boot_idx[i : i + chunk]) for i in range(0, len(boot_idx), chunk)]
        return np.median(np.concatenate(parts), axis=-1)

    rows = []
    yhats = {m: _wide(fc, f"yhat_{m}").to_numpy() for m in MODELS}
    for m in MODELS:
        r2 = r2_by_seed(yhats[m])
        boot = boot_median(lambda idx, m=m: r2_by_seed(yhats[m], idx))
        cw = np.array([ic.clark_west(y, yhats[m][:, s], bench) for s in range(r2.size)])
        rows.append(
            {
                "freq": freq,
                "months": FREQUENCIES[freq],
                "model": m,
                "n_forecasts": T,
                "first_forecast": fc["date"].min(),
                "last_forecast": fc["date"].max(),
                "n_train_first": int(n_train[0]),
                "p_over_n_first": p / n_train[0],
                "p_over_n_mean": float(np.mean(p / n_train)),
                "r2oos": float(np.median(r2)),
                "r2oos_seed_min": float(r2.min()),
                "r2oos_seed_max": float(r2.max()),
                "r2oos_boot_lo": float(np.quantile(boot, 0.05)),
                "r2oos_boot_hi": float(np.quantile(boot, 0.95)),
                "cw_stat": float(np.median(cw[:, 0])),
                "cw_pvalue": float(np.median(cw[:, 1])),
                "cw_share_reject": float(np.mean(cw[:, 1] < SIGNIFICANCE)),
            }
        )

    # Ridge vs. Lasso: DM on e_lasso^2 - e_ridge^2, so a positive statistic favors Ridge.
    e_r = y[:, None] - yhats["ridge"]
    e_l = y[:, None] - yhats["lasso"]
    dm = np.array([ic.diebold_mariano(e_l[:, s], e_r[:, s], h=1) for s in range(e_r.shape[1])])
    gap = r2_by_seed(yhats["ridge"]) - r2_by_seed(yhats["lasso"])
    gap_boot = boot_median(
        lambda idx: r2_by_seed(yhats["ridge"], idx) - r2_by_seed(yhats["lasso"], idx)
    )
    rows.append(
        {
            "freq": freq,
            "months": FREQUENCIES[freq],
            "model": "ridge_minus_lasso",
            "n_forecasts": T,
            "r2oos": float(np.median(gap)),
            "r2oos_seed_min": float(gap.min()),
            "r2oos_seed_max": float(gap.max()),
            "r2oos_boot_lo": float(np.quantile(gap_boot, 0.05)),
            "r2oos_boot_hi": float(np.quantile(gap_boot, 0.95)),
            "share_seeds_ridge_better": float(np.mean(gap > 0)),
            "dm_stat": float(np.median(dm[:, 0])),
            "dm_pvalue": float(np.median(dm[:, 2])),
            "dm_share_reject": float(np.mean(dm[:, 2] < SIGNIFICANCE)),
        }
    )
    return rows


def summarize(fc, n_boot=N_BOOT):
    """The results table: every rung, ordered from monthly to annual."""
    freqs = [f for f in FREQUENCIES if f in set(fc["freq"])]
    return pd.DataFrame([row for f in freqs for row in summarize_rung(fc, f, n_boot)])


def diagnostics(fc):
    """Theory-linked diagnostics per (rung, forecast date), as medians across seeds.

    - ``lasso_nsel``: predictors Lasso keeps; ``lasso_empty`` is the share of seeds
      in which it keeps none, the real-data counterpart of Table 1's #Zero.
    - ``ridge_lambda`` and ``lasso_lambda``: CV-chosen penalties. Theorem 3 implies
      Ridge's lambda-hat falls as signals strengthen. They are on y's scale, which
      differs across frequencies, so compare Ridge's across rungs as lambda / sd(y)
      (the exhibits do).
    - ``ridge_floor``: share of seeds in which CV chose the smallest lambda on
      glmnet's default path (1e-4 x lambda_max), so the grid, not the data, bound
      how little Ridge shrinks.
    """
    g = fc.assign(lasso_empty=fc["nsel_lasso"] == 0).groupby(["freq", "date"])
    out = pd.DataFrame(
        {
            "lasso_nsel": g["nsel_lasso"].median(),
            "lasso_empty": g["lasso_empty"].mean(),
            "ridge_lambda": g["lambda_ridge"].median(),
            "lasso_lambda": g["lambda_lasso"].median(),
            "ridge_floor": g["floor_ridge"].mean(),
            "n_train": g["n_train"].first(),
        }
    ).reset_index()
    out["months"] = out["freq"].map(FREQUENCIES)
    return out.sort_values(["months", "date"]).reset_index(drop=True)


def output_paths(panel_name, output_dir=OUTPUT_DIR):
    """Paths of the three extension outputs for a panel."""
    return {
        k: Path(output_dir) / f"extension_{k}_{panel_name}.parquet"
        for k in ("forecasts", "results", "diagnostics")
    }


def main(panel_name="G"):
    """Run every rung and seed, then write forecasts, results and diagnostics."""
    paths = output_paths(panel_name)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fc = run_all_forecasts(panel_name)
    fc.to_parquet(paths["forecasts"])
    results = summarize(fc)
    results.to_parquet(paths["results"])
    diagnostics(fc).to_parquet(paths["diagnostics"])
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(results[["freq", "model", "n_forecasts", "r2oos", "r2oos_boot_lo",
                       "r2oos_boot_hi", "cw_pvalue", "dm_stat", "dm_pvalue"]])  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in PANELS else "G")
