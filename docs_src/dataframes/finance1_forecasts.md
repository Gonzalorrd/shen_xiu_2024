
**Description:** Every out-of-sample forecast behind our Finance 1 row of Table 2 (Shen and Xiu, 2024). Each model is trained on an expanding window that starts in 1948 and forecasts the next year's log equity premium (S&P 500 log return minus the log compounded T-bill return), from 1965 to 2021: 57 forecasts per model and seed. Predictors are standardized with the training window's own mean and standard deviation.

**Columns:** `panel` (G = Goyal's posted data, R = rebuilt from CRSP, FRED and Shiller), `model`, `seed` (0-49 for the stochastic models; OLS runs once), `date` (the year being forecast), `y` (realized premium), `y_hat` (forecast), `benchmark` (prevailing mean of the premium up to the previous year), `n_train` (training observations), `lambda_` (the chosen penalty, for the neural networks), `n_selected`.

**How it is built:** `src/run_finance1.py`, using the engine in `src/expanding_window.py` and the models in `src/models.py`. The out-of-sample R² is `1 - sum((y - y_hat)^2) / sum((y - benchmark)^2)`.

**Robustness rows** for the other three premium definitions are in `finance1_r2oos_robustness.csv` (R² only).
