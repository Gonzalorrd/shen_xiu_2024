# Manually-Created Data

This folder is used to hold manually created data that cannot be easily replicated.
You may keep data here and keep it under version control if it is small enough.
Keeping this data under version control can provide some peace of mind
that the data is not inadvertently modified.
Also, keep in mind that Git LFS is a good option if the data is large.

## Finance 1 results (Table 2 replication and update)

The long Finance 1 runs are opt-in, like the Monte Carlo's: their results are
committed here, so a clean clone builds Tables B1 and C2, Figures B1 and C2
and the report's numbers without rerunning them and without WRDS.
`src/finance1_files.py` lists the files, and `src/test_finance1_files.py`
checks them against the code that writes them.

| File | Written by | Rerun with |
|---|---|---|
| `finance1_r2oos_G.csv`, `finance1_r2oos_R.csv` | `src/run_finance1.py` | `doit -a run_finance1:G`, `doit -a run_finance1:R` |
| `finance1_r2oos_robustness_G.csv`, `finance1_r2oos_robustness_R.csv` | `src/run_finance1.py` | the same |
| `finance1_forecasts_G.parquet` | `src/run_finance1.py` | `doit -a run_finance1:G` |
| `finance1_rf_cv_trees.csv`, `finance1_nn_wide_grid.csv`, `finance1_nn_centred.csv` | `src/run_finance1_rules.py` | `doit -a run_finance1_rules` |
| `finance1_update_r2oos.csv`, `finance1_update_cumulative_gain.csv` | `src/run_update.py` | `doit -a run_update`, after `doit -a run_finance1:R` |

Everything here is an aggregate (R², the networks' cross-validation choices of
λ, or the lines of Figure C2), except the Panel G forecasts, which are built
from Goyal's posted data. Figure C2's file holds the numbers the figure plots:
for each model's median seed, the running sum of the benchmark's squared
forecast errors minus the model's, scaled by the benchmark's total, from which
the realized premium cannot be recovered.
The Panel R forecasts, the replication's and the update's, are never
committed, because their realized premium is built from CRSP's index level,
licensed through WRDS: `doit -a run_finance1:R` and `doit -a run_update` write
them to `_output/`, which git ignores. Panel R, and so every rerun that needs
it (`run_finance1:R`, `run_finance1_rules` and `run_update`), needs the WRDS
pulls.
