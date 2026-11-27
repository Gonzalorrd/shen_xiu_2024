shen_xiu_2024
=============

## About this project

Replication and extension of Shen and Xiu (2024), Can Machines Learn Weak Signals? Ridge vs Lasso under weak signals: Monte Carlo (Figure 5) and the market equity premium (Table 2, Finance 1), with predictors rebuilt from Shiller, FRED, and CRSP and reconciled against Goyal's posted data.

## Extension

**What we agreed.** We compare Ridge and Lasso on the US equity premium at four frequencies: monthly, quarterly, semi-annual and annual (h = 1, 3, 6 and 12 months). Each frequency uses one-step-ahead forecasts. This applies the paper's method at new frequencies. Sampling every h months removes the overlapping-returns problem by construction, so we don't have to correct for it afterwards. (This is "design B" in our pitch notes, chosen over overlapping h-month targets with HAC corrections.)

**Why it adds something the paper lacks.** In the paper's theory, the winner between shrinkage (Ridge) and selection (Lasso) depends on signal strength. The equity-premium evidence (Table 2, Finance 1) uses a single annual frequency, so signal strength never varies. Moving up the frequency ladder raises the predictable share of each period's return. It also moves the problem along the paper's p/n axis, from 14/204 ≈ 0.07 to 14/17 ≈ 0.82 in the first window. Table 2 also reports no forecast-comparison test and no sensitivity to the random CV folds, so we add both.

**Who would clone it.** A researcher choosing a regularizer for a market-timing model at their own rebalancing frequency, who today has only an annual result to go on. They run `doit` and get Ridge vs. Lasso at that frequency, with proper tests and a diagnostic of whether their problem is in the weak-signal regime. Anyone using the Welch–Goyal predictors can add a predictor or a model and rerun the whole comparison.

**Design.** The code is in `src/run_extension.py`.
- **Data:** Welch–Goyal panels at the four frequencies, aggregated from monthly data with the same rules at every frequency.
  - Target: the log equity premium on compounded T-bills (`TARGET`).
  - Predictors: the 14 monthly Welch–Goyal predictors, with release-lagged inflation (`infl_pit`), so that every forecast uses only published data.
  - The extension currently runs on Goyal's posted workbook, read by `src/interim_goyal_panels.py`. Its panels equal the data workstream's Panel G to floating-point precision, and a test checks this. Once the data pipeline is merged, the extension reads `src/build_predictors.py` instead, and Panel R (rebuilt from primary sources) runs through the same code.
- **Forecasts:** expanding window, training targets from 1948, out-of-sample forecasts from 1965 through `END_DATE`.
  - Every model is refit and retuned at every forecast origin.
  - To forecast period t, we train on (y_s, x_{s-1}) for s < t, so no training target overlaps the forecast.
  - Forecast counts: 732, 244, 122 and 61.
- **Models:**
  - Ridge and Lasso: glmnet-style, with λ chosen by the paper's random 10-fold CV, and the same folds for both models at each origin.
  - OLS, for reference.
  - The prevailing mean, as the benchmark.
- **Seeds:** the CV folds are random, so every frequency is run under 20 seeds derived from one committed constant. Headline numbers are medians across seeds, the same rule as our Finance 1 replication. Seed ranges are reported.
- **Inference:**
  - Out-of-sample R² against the prevailing mean, with 90% moving-block bootstrap bands.
  - Diebold–Mariano with the Harvey–Leybourne–Newbold correction for Ridge vs. Lasso.
  - Clark–West for each model vs. the benchmark.
  - Errors are one-step-ahead and non-overlapping, so no long HAC lag is needed.
- **Diagnostics from the theory:**
  - The share of windows in which Lasso keeps no predictor, the real-data counterpart of Table 1's "#Zero".
  - Ridge's CV-chosen λ̂, which Theorem 3 says falls as signals strengthen.

**Hypotheses and decision rules.** These were fixed before any extension result was computed.
- **H1: Ridge beats Lasso at every frequency.**
  - It holds at a frequency if Ridge's median out-of-sample R² exceeds Lasso's.
  - The difference is significant if the one-sided Diebold–Mariano p-value is below 0.05 (median across seeds).
  - We report at how many of the four frequencies H1 holds, and how many are significant.
- **H2: Ridge's advantage narrows as the frequency gets coarser.**
  - The advantage is the Ridge − Lasso gap in out-of-sample R², in percentage points.
  - **Supported** if the gap falls at every step from monthly to annual.
  - **Partly supported** if the gap is smaller at annual than at monthly, but not at every step.
  - **Not supported** otherwise.
  - Bootstrap bands on the gap show whether the differences exceed noise.
- **Caveat we state up front.** Signal per period grows roughly with h, but the number of observations shrinks roughly as n/h, so H2 is not guaranteed. If Ridge's advantage does not depend on frequency, that is a finding, not a failure.

**Tests** (`src/test_extension.py`):
- the predictors, rung dates and first-window sizes (204, 68, 34, 17);
- training windows end before each forecast;
- the monthly target equals the monthly log excess return;
- the same seed gives identical output;
- Ridge and Lasso match scikit-learn at fixed λ, and Lasso's λ_max zeroes every coefficient;
- Diebold–Mariano, Clark–West and Newey–West match hand-computed values;
- the interim panels follow the data workstream's aggregation rules and equal its Panel G.

**Outputs:**
- Table C3: R²oos by frequency and model, with the DM and Clark–West tests.
- Figure C3: R²oos and the Ridge − Lasso gap against p/n, with bootstrap bands.
- Figure C4: Lasso's active set and Ridge's λ̂ through time, by frequency.

## Quick Start

The quickest way to run code in this repo is to use the following steps.

You must have TexLive (or another LaTeX distribution) installed on your computer and available in your path.
You can do this by downloading and installing it from here ([windows](https://tug.org/texlive/windows.html#install)
and [mac](https://tug.org/mactex/mactex-download.html) installers).


First, you must have the `conda` package manager installed (e.g., via Anaconda). However, I recommend using `mamba`, via [miniforge](https://github.com/conda-forge/miniforge) as it is faster and more lightweight than `conda`.

Create and activate the conda environment:
```bash
conda env create -f environment.yml
conda activate shen_xiu_2024
```

Finally, run the project tasks:
```bash
doit
```
And that's it!


### Running R Code

This project includes R code. The R dependencies are managed alongside Python dependencies.

The `environment.yml` file includes R packages. After creating the conda environment, R will be available.

Make sure to uncomment the RMarkdown task from the `dodo.py` file, then run `doit` as before.


### Other commands

#### Unit Tests and Doc Tests

You can run the unit test, including doctests, with the following command:
```
pytest --doctest-modules
```

You can build the documentation with:
```
rm ./src/.pytest_cache/README.md
jupyter-book build -W ./
```
Use `del` instead of rm on Windows


#### Setting Environment Variables

You can [export your environment variables](https://stackoverflow.com/questions/43267413/how-to-set-environment-variables-from-env-file)
from your `.env` files like so, if you wish. This can be done easily in a Linux or Mac terminal with the following command:
```bash
set -a  # automatically export all variables
source .env
set +a
```
On Windows (PowerShell):
```powershell
Get-Content .env | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') } }
```

### Formatting

This project uses [Ruff](https://docs.astral.sh/ruff/) for linting and formatting Python code.

```bash
# Auto-fix linting issues (e.g., unused imports, undefined names)
ruff check . --fix

# Format code (consistent style, spacing, line length)
ruff format .

# Sort imports, then fix linting issues, then format
ruff format . && ruff check --select I --fix . && ruff check --fix .
```

- `ruff check --fix` applies safe auto-fixes for linting violations
- `ruff format` formats code similar to Black
- `--select I` targets only import sorting rules (isort-compatible)

### General Directory Structure

 - The `assets` folder is used for things like hand-drawn figures or other
   pictures that were not generated from code. These things cannot be easily
   recreated if they are deleted.

 - The `_output` folder, on the other hand, contains dataframes and figures that are
   generated from code. The entire folder should be able to be deleted, because
   the code can be run again, which would again generate all of the contents.

 - The `data_manual` is for data that cannot be easily recreated. This data
   should be version controlled. Anything in the `_data` folder or in
   the `_output` folder should be able to be recreated by running the code
   and can safely be deleted.

 - I'm using the `doit` Python module as a task runner. It works like `make` and
   the associated `Makefile`s. To rerun the code, install `doit`
   (https://pydoit.org/) and execute the command `doit` from the `src`
   directory. Note that doit is very flexible and can be used to run code
   commands from the command prompt, thus making it suitable for projects that
   use scripts written in multiple different programming languages.

 - I'm using the `.env` file as a container for absolute paths that are private
   to each collaborator in the project. You can also use it for private
   credentials, if needed. It should not be tracked in Git.

### Data and Output Storage

I'll often use a separate folder for storing data. Any data in the data folder
can be deleted and recreated by rerunning the PyDoit command (the pulls are in
the dodo.py file). Any data that cannot be automatically recreated should be
stored in the "data_manual" folder. Because of the risk of manually-created data
getting changed or lost, I prefer to keep it under version control if I can.
Thus, data in the "_data" folder is excluded from Git (see the .gitignore file),
while the "data_manual" folder is tracked by Git.

Output is stored in the "_output" directory. This includes dataframes, charts, and
rendered notebooks. When the output is small enough, I'll keep this under
version control. I like this because I can keep track of how dataframes change as my
analysis progresses, for example.

Of course, the _data directory and _output directory can be kept elsewhere on the
machine. To make this easy, I always include the ability to customize these
locations by defining the path to these directories in environment variables,
which I intend to be defined in the `.env` file, though they can also simply be
defined on the command line or elsewhere. The `settings.py` is responsible for
loading these environment variables and doing some preprocessing on them.
The `settings.py` file is the entry point for all other scripts to these
definitions. That is, all code that references these variables and others are
loaded by importing `config`.

### Naming Conventions

 - **`pull_` vs `load_`**: Files or functions that pull data from an external
 data source are prepended with "pull_", as in "pull_fred.py". Functions that
 load data that has been cached in the "_data" folder are prepended with "load_".
 For example, inside of the `pull_CRSP_Compustat.py` file there is both a
 `pull_compustat` function and a `load_compustat` function. The first pulls from
 the web, whereas the other loads cached data from the "_data" directory.


### Dependencies and Virtual Environments

#### Working with `conda` environments

This project uses conda for environment management. The dependencies are stored in `environment.yml`.

To create/update the environment:
```bash
conda env create -f environment.yml
# or to update an existing environment:
conda env update -f environment.yml
```

To activate the environment:
```bash
conda activate shen_xiu_2024
```

To export the current environment:
```bash
conda env export > environment.yml
```

**Tip:** Consider using `mamba` instead of `conda` for faster package resolution. Install via [miniforge](https://github.com/conda-forge/miniforge).

