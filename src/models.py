"""Forecasting models for the Finance 1 replication (Table 2 of Shen & Xiu, 2024).

Every model follows the interface ``expanding_window.run`` expects: ``fit(X, y)``
returns the fitted model, ``predict(X)`` returns one forecast per row, and every
model keeps an unpenalized intercept. Inputs arrive already standardized with
the training window's moments.

Models so far:

- ``MinNormOLS``: OLS / "Ridgeless" (Table 2, column OLS/Ridgeless).

Ridge and Lasso (through ``penalized.py``), random forest, GBRT and the two
neural networks are added in later pull requests (team plan, Section 2.3).
"""

import numpy as np


class MinNormOLS:
    """Least squares with an intercept; the minimum-norm solution when X is rank deficient.

    In Finance 1 the first window has 17 observations for 16 predictors plus an
    intercept, and two predictors are exact linear combinations of others
    (d/e = d/p - e/p and tms = lty - tbl). ``numpy.linalg.lstsq`` then returns
    the minimum-norm coefficients, which is the "Ridgeless" limit of Ridge as
    the penalty goes to zero (Appendix B.4).

    Because the predictors are centred in the training window, the intercept
    column is orthogonal to them: the intercept equals the training mean of y,
    and the minimum-norm choice only affects the slopes.
    """

    def fit(self, X, y):
        """Fit [1, X] @ beta = y by minimum-norm least squares."""
        X = np.asarray(X, dtype=float)
        design = np.column_stack([np.ones(len(X)), X])
        beta = np.linalg.lstsq(design, np.asarray(y, dtype=float), rcond=None)[0]
        self.intercept_, self.coef_ = beta[0], beta[1:]
        self.n_selected_ = int(np.count_nonzero(self.coef_))
        return self

    def predict(self, X):
        """Forecast intercept + X @ coef."""
        return self.intercept_ + np.asarray(X, dtype=float) @ self.coef_
