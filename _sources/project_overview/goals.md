# Goals

## Questions

1. **Does the paper's result reproduce?** In simulated data with weak signals,
   does cross-validated Ridge beat the zero predictor while Lasso does not
   (Figure 5, Table 1)? On the annual US equity premium, do the shrinkage methods
   beat their sparse counterparts (Table 2, Finance 1)?
2. **Can the data be rebuilt without Goyal's file?** Which Welch--Goyal predictors
   can be reconstructed from primary sources, and how closely do they match?
3. **Does the result hold with data through 2025?**
4. **Does it hold at other frequencies?** The paper's theory says the winner depends
   on signal strength and on the ratio of predictors to observations, but its
   equity-premium evidence uses one annual frequency, where neither varies.

## How success is judged

Every tolerance was committed to the repository before the results it checks
existed, so the git history shows that no tolerance was set or loosened after the
numbers existed. One numerical-hygiene step came after the first Monte Carlo
results: differences in Δ below 10⁻¹⁰, which are rounding noise, are set to zero.
It does not touch any tolerance or any of the paper's numbers.

- **Monte Carlo:** each quartile of Table 1 within a tolerance fixed in advance:
  about three Monte Carlo standard errors of one simulation, or about two once the
  noise in the paper's own table is counted too; and the paper's qualitative claim (Ridge's
  median below zero, Lasso's not, at weak signal).
- **Finance 1:** the OLS out-of-sample $R^2$, which involves no tuning, within two
  points of the paper's; every method with the paper's sign; each shrinkage
  method ahead of its sparse counterpart.
- **Data:** each rebuilt series held to a correlation threshold with Goyal's
  (a series that misses it is reported, not adjusted); accounting identities
  exact; no gaps over the sample.
- **Extension:** two hypotheses with decision rules fixed in advance. H1: Ridge
  beats Lasso at every frequency. H2: Ridge's advantage narrows as the frequency
  gets coarser. A hypothesis that fails is reported as a finding.

## Who this is for

A researcher who uses the Welch--Goyal predictors, or who must choose between
shrinkage and selection for a forecasting model at their own frequency, can
clone the repository, run `doit`, and get rebuilt predictors through the latest
month together with the Ridge-against-Lasso comparison and its tests. They can
also add a predictor or a model and rerun everything.
