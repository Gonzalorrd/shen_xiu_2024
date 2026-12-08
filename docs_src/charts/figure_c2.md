
**Description:** The update of our Finance 1 replication. Same design, models, grids and seeds as Figure B1, run on our rebuilt Panel R (CRSP, FRED and Shiller, with Goyal's b/m, eqis and dfr) through the last complete year, 2025. The shaded years (2022 onward) are new relative to the paper's sample. Each line ends at the model's 1965-2025 out-of-sample R², the third column of Table C2.

**How to read it:** A rising line means the model beat the prevailing-mean benchmark that year. Four new years are too few to judge on their own; what matters is whether the paper's signs and shrinkage-beats-selection rankings still hold over 1965-2025, which is the verdict reported with Table C2.

**What does this add that other charts might not?** It shows whether the post-2021 years move any model's cumulative record, and compares the rebuilt-data paths with the Goyal-data paths in Figure B1.

**Formulas Used:** Same as Figure B1, with the benchmark's total squared error taken over 1965-2025.

**Where it is built:** only where the update's Panel R forecasts exist. They are not committed, because their realized premium is built from CRSP's index level, so on a clean clone `doit` skips this chart and says why. `doit -a run_finance1:R` and then `doit -a run_update`, with access to WRDS, write them, and the next `doit` draws it. Table C2 and the verdict need only committed files.
