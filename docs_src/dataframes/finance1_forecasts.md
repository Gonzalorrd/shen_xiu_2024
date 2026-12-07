
**Description:** Every out-of-sample forecast behind our Finance 1 row of Table 2 (Shen and Xiu, 2024). Each model is trained on an expanding window that starts in 1948 and forecasts the next year's log equity premium as Giannone, Lenza and Primiceri (2021) define it, the processing the paper's footnote 16 names: `log(Index_t + D12_t) - log(Index_{t-1}) - log(1 + Rfree_t)`, with the S&P 500 level, its 12-month dividends and the annual risk-free rate (`eq_prem_glp`). Forecasts run from 1965 to 2021: 57 forecasts per model and seed. Predictors are standardized with the training window's own mean and standard deviation.

**Columns:** `panel` (G = Goyal's posted data, R = rebuilt from CRSP, FRED and Shiller), `model`, `seed` (0-49 for the stochastic models; OLS runs once), `date` (the year being forecast), `y` (realized premium), `y_hat` (forecast), `benchmark` (prevailing mean of the premium up to the previous year), `n_train` (training observations), `lambda_` (the penalty that cross-validation chose in that window: glmnet's λ for Ridge and Lasso, as `penalized.fit_cv` picks it, and the weight λ on the ℓ2 or ℓ1 penalty for the two networks, from Table B2's grid of log λ in [-2, 1]; empty for OLS, RF and GBRT), `n_selected` (the number of non-zero coefficients: all 16 for OLS and Ridge, which set none to zero, and those Lasso keeps; empty for the other models).

**How it is built:** `src/run_finance1.py`, using the engine in `src/expanding_window.py` and the models in `src/models.py`. The out-of-sample R² is `1 - sum((y - y_hat)^2) / sum((y - benchmark)^2)`.

**Robustness rows** are in `finance1_r2oos_robustness.csv` (R² only):

- `eq_prem_glp_rfcomp`: the same premium with the compounded monthly risk-free rate. It differs from the main target only in the risk-free convention.
- Four premium definitions built from CRSP's S&P 500 return: simple or log premium, each with Goyal's or the compounded risk-free rate.
