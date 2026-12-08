
**Description:** The update of our Finance 1 replication. Same design, models, grids and seeds as Figure B1, run on our rebuilt Panel R (CRSP, FRED and Shiller, with Goyal's b/m, eqis and dfr) through the last complete year, 2025. The shaded years (2022 onward) are new relative to the paper's sample. Each line ends at the model's 1965-2025 out-of-sample R², the third column of Table C2.

**How to read it:** A rising line means the model beat the prevailing-mean benchmark that year. Four new years are too few to judge on their own; what matters is whether the paper's signs and shrinkage-beats-selection rankings still hold over 1965-2025, which is the verdict reported with Table C2.

**What does this add that other charts might not?** It shows whether the post-2021 years move any model's cumulative record, and compares the rebuilt-data paths with the Goyal-data paths in Figure B1.

**Formulas Used:** Same as Figure B1, with the benchmark's total squared error taken over 1965-2025.

**Where it is built:** from committed files, like Table C2 and the verdict. `src/run_update.py` writes each line, a model's cumulative gain by year (`finance1_update_cumulative_gain.csv`), next to the update's R², so a clean clone draws this chart without the update's forecasts or WRDS. The forecasts are not committed, because their realized premium is built from CRSP's index level; the gains are aggregates of forecast errors, the numbers the chart plots.
