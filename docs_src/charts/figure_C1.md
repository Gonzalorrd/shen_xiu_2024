**Description:** Figure C1 of Appendix C.3. For four predictors (d/p, ntis, svar and dfy), the top row overlays our rebuilt monthly series (Panel R, blue) on Goyal's (Panel G, orange), and the bottom row plots the difference R - G.

**Takeaway:** d/p, svar and dfy are nearly indistinguishable from Goyal's. ntis, which we build from NYSE stock-level issuance, is the loosest of the four, though it still passes its pre-registered threshold. The d/p difference is zero before 1988. Its two largest gaps are November 2017, where Goyal's posted index level is wrong (his own CRSP returns agree with ours), and the last months of 2025, where our Shiller file is a later vintage than Goyal's. From 1988 there are also small differences between quarter ends, where the two files' monthly dividends differ; they agree at the quarter ends. The exact correlations and gap dates are in the generated caption (`_output/figure_C1_caption.tex`) and in Table C1.

**Formulas Used:** d/p = log D12 - log P; ntis = 12-month sum of NYSE net issues / NYSE market cap; svar = sum of squared daily S&P 500 returns in the month; dfy = BAA - AAA (Welch and Goyal, 2008).

**Data Cleaning Information:** Built by `src/build_predictors.py` (Panels G and R) and plotted by `src/validate_data.py`.

**What does this add that other charts might not?** Table C1 condenses each series to one correlation. This chart shows where in time the two sources disagree, which a single number hides.
