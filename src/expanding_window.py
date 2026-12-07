"""Expanding-window out-of-sample forecasting engine (Appendix B.3).

This is the engine behind the Finance 1 replication (Table 2) and the
frequency-ladder extension. It turns a contract panel from
``build_predictors.py`` into one out-of-sample forecast per origin.

Design (Appendix B.3; Shen & Xiu 2024, Section 4.1 and footnotes 15 and 17):

- Data pairs. Row t of a panel holds the predictors observed at the END of
  period t and the return earned DURING period t. A forecast of y_t uses
  x_{t-1}, so the design pairs each target with the previous row's predictors.
- Expanding window. To forecast period t, the model is trained on every pair
  (y_s, x_{s-1}) with first_train <= s <= t - 1 - purge. For Finance 1
  (first_train = 1948, first forecast 1965) this gives 57 forecasts, and the
  first window has 17 observations.
- In-window standardization. Predictors are standardized with the mean and
  standard deviation of the training window only (footnote 15), so no future
  moments leak into a forecast. The test row is scaled with the same moments.
- Benchmark. The prevailing mean: the average of the training targets
  (footnote 17). Every model keeps an unpenalized intercept, so "zero
  predictor" in the paper's theory means "intercept only" here.
- purge. Drops the last ``purge`` training pairs before each origin. It is 0
  for one-step-ahead forecasts (Finance 1, design B of the extension) and
  h - 1 for overlapping h-period targets (design A), so no training target
  overlaps the forecast period.

Model interface. ``model`` is any object with ``fit(X, y)`` and
``predict(X)`` on NumPy arrays. If, after fitting, it has a ``lambda_`` or
``n_selected_`` attribute, the engine records them (Ridge/Lasso report the
CV-chosen penalty and the number of non-zero coefficients). ``run`` clones the
model at each origin with ``copy.deepcopy``, so no state carries over between
windows. A non-finite forecast (a model that diverged) raises at once:
``r2oos`` sums with pandas, which skips NaN, so it would otherwise drop that
year from the model's errors only and overstate R2oos.

Output contract (team plan, Section 3): ``run`` returns one row per forecast
origin, indexed by the origin's period-end ``date``, with columns
``y``, ``y_hat``, ``benchmark``, ``n_train``, ``lambda_`` and ``n_selected``.
``r2oos`` turns that frame into the paper's out-of-sample R2 in percent.
"""

import copy

import numpy as np
import pandas as pd


def make_design(panel, target, predictors):
    """Pair each target y_t with the previous period's predictors x_{t-1}.

    Returns a frame indexed like ``panel`` with the lagged predictor columns and
    a ``y`` column. The first row has no lagged predictors and is dropped, as is
    any row with a missing target or predictor.
    """
    lagged = panel[predictors].shift(1)
    design = pd.concat([lagged, panel[target].rename("y")], axis=1)
    return design.dropna()


def standardize_in_window(x_train, x_test):
    """Scale train and test predictors with the training window's mean and std only.

    A column that is constant inside the window keeps its centred value (zero)
    instead of dividing by zero.
    """
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0, ddof=1)
    std = np.where(std > 0, std, 1.0)
    return (x_train - mean) / std, (x_test - mean) / std


def run(
    panel,
    model,
    start,
    purge=0,
    *,
    target,
    predictors,
    first_train=None,
    end=None,
):
    """Expanding-window forecasts of ``target`` from lagged ``predictors``.

    Parameters
    ----------
    panel : DataFrame
        A contract panel (period-end DatetimeIndex, Goyal-coded columns).
    model : object
        Has ``fit(X, y)`` and ``predict(X)``; cloned at every origin.
    start : str or Timestamp
        First forecast origin, e.g. "1965" for Finance 1.
    purge : int
        Number of most recent training pairs dropped before each origin.
    target : str
        Column holding y_t, e.g. ``build_predictors.FINANCE1_TARGET``.
    predictors : list of str
        Predictor columns; they are lagged one period inside ``make_design``.
    first_train : str or Timestamp, optional
        First period whose target may enter a training window (e.g. "1948").
        Defaults to the first period with lagged predictors.
    end : str or Timestamp, optional
        Last forecast origin (e.g. "2021" for the replication). Defaults to the
        last period of the panel.

    Returns
    -------
    DataFrame indexed by forecast origin with columns y, y_hat, benchmark,
    n_train, lambda_ and n_selected (NaN when the model does not report them).
    """
    if purge < 0:
        raise ValueError("purge must be a non-negative number of periods.")
    design = make_design(panel, target, predictors)
    if first_train is not None:
        design = design.loc[first_train:]
    sample = design.loc[:end] if end is not None else design
    origins = sample.loc[start:].index
    if len(origins) == 0:
        raise ValueError(f"No forecast origins between {start} and {end}.")

    x_all = sample[predictors].to_numpy(dtype=float)
    y_all = sample["y"].to_numpy(dtype=float)
    positions = {date: i for i, date in enumerate(sample.index)}

    rows = []
    for origin in origins:
        t = positions[origin]
        last_train = t - purge  # exclusive: pairs 0 .. t-1-purge
        if last_train < 1:
            raise ValueError(f"No training data before origin {origin.date()}.")
        x_train, x_test = standardize_in_window(
            x_all[:last_train], x_all[t : t + 1]
        )
        y_train = y_all[:last_train]
        fitted = copy.deepcopy(model).fit(x_train, y_train)
        y_hat = float(np.asarray(fitted.predict(x_test)).ravel()[0])
        if not np.isfinite(y_hat):
            raise FloatingPointError(
                f"{type(model).__name__} gave a non-finite forecast for "
                f"{origin.date()}; r2oos would skip it and overstate R2oos."
            )
        rows.append(
            {
                "date": origin,
                "y": y_all[t],
                "y_hat": y_hat,
                "benchmark": y_train.mean(),
                "n_train": last_train,
                "lambda_": getattr(fitted, "lambda_", np.nan),
                "n_selected": getattr(fitted, "n_selected_", np.nan),
            }
        )
    return pd.DataFrame(rows).set_index("date")


def r2oos(forecasts):
    """Out-of-sample R2 in percent against the prevailing-mean benchmark (footnote 17).

    R2oos = 1 - sum (y - y_hat)^2 / sum (y - benchmark)^2, times 100.
    """
    sse_model = ((forecasts["y"] - forecasts["y_hat"]) ** 2).sum()
    sse_benchmark = ((forecasts["y"] - forecasts["benchmark"]) ** 2).sum()
    return 100 * (1 - sse_model / sse_benchmark)
