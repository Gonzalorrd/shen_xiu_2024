
**Description:** The Welch-Goyal cumulative diagnostic for our Finance 1 replication on Panel G. Each line is the running sum, from 1965, of the prevailing-mean benchmark's squared forecast error minus the model's, divided by the benchmark's total over 1965-2021 and shown in percent. A rising line means the model beat the benchmark that year; each line ends exactly at the model's out-of-sample R² in Table B1. A stochastic model is shown under its median seed.

**Layout:** Each shrinkage method (blue) sits next to its sparse counterpart (orange): Ridge vs Lasso, random forest vs gradient boosting, NN(ℓ2) vs NN(ℓ1). These three panels share one vertical scale. OLS/Ridgeless has its own panel and scale because its losses are an order of magnitude larger.

**What does this add that other charts might not?** With only 57 forecasts, one R² number can hinge on a few years. The paths show *when* each model gains or loses against the benchmark, and whether the shrinkage method's edge over its sparse counterpart is steady or comes from a handful of episodes.

**Formulas Used:** gain(t) = 100 × Σ_{s ≤ t} [(y_s − benchmark_s)² − (y_s − ŷ_s)²] / Σ_{s=1965}^{2021} (y_s − benchmark_s)².
