"""Run or update the project. This file uses the `doit` Python package. It works
like a Makefile, but is Python-based

"""

#######################################
## Configuration and Helpers for PyDoit
#######################################
## Make sure the src folder is in the path
import sys

sys.path.insert(1, "./src/")

import getpass
import shutil
from os import environ
from pathlib import Path

from doit.tools import config_changed

from settings import MC_GLMNET_DRAWS, MC_PYTHON_DRAWS, config

DOIT_CONFIG = {"backend": "sqlite3", "dep_file": "./.doit-db.sqlite"}


BASE_DIR = config("BASE_DIR")
DATA_DIR = config("DATA_DIR")
MANUAL_DATA_DIR = config("MANUAL_DATA_DIR")
OUTPUT_DIR = config("OUTPUT_DIR")
OS_TYPE = config("OS_TYPE")
# Windows sets USERNAME, not USER; fall back to the login name.
USER = config("USER", default=getpass.getuser(), cast=str)

## Helpers for handling Jupyter Notebook tasks
environ["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"

# fmt: off
## Helper functions for automatic execution of Jupyter notebooks
def jupyter_execute_notebook(notebook_path):
    return f"jupyter nbconvert --execute --to notebook --ClearMetadataPreprocessor.enabled=True --inplace \"{notebook_path}\""
def jupyter_to_html(notebook_path, output_dir=OUTPUT_DIR):
    return f'jupyter nbconvert --to html --output-dir="{output_dir}" "{notebook_path}"'
def jupyter_to_md(notebook_path, output_dir=OUTPUT_DIR):
    """Requires jupytext"""
    return f'jupytext --to markdown --output-dir="{output_dir}" "{notebook_path}"'
def jupyter_clear_output(notebook_path):
    """Clear the output of a notebook"""
    return f"jupyter nbconvert --ClearOutputPreprocessor.enabled=True --ClearMetadataPreprocessor.enabled=True --inplace \"{notebook_path}\""
# fmt: on


def mv(from_path, to_path):
    """Move a file to a folder"""
    from_path = Path(from_path)
    to_path = Path(to_path)
    to_path.mkdir(parents=True, exist_ok=True)
    if OS_TYPE == "nix":
        command = f'mv "{from_path}" "{to_path}"'
    else:
        command = f'move "{from_path}" "{to_path}"'
    return command


def copy_file(origin_path, destination_path, mkdir=True):
    """Create a Python action for copying a file."""

    def _copy_file():
        origin = Path(origin_path)
        dest = Path(destination_path)
        if mkdir:
            dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, dest)

    return _copy_file


##################################
## Begin rest of PyDoit tasks here
##################################


def task_config():
    """Create empty directories for data and output if they don't exist"""
    return {
        "actions": ["python ./src/settings.py"],
        "targets": [DATA_DIR, OUTPUT_DIR],
        "file_dep": ["./src/settings.py"],
        "clean": [],
    }


###############################################################
## Data workstream: predictor panels (Appendix C, Part I)
###############################################################

GOYAL_FREQUENCIES = ["monthly", "quarterly", "annual"]
PANEL_FREQUENCIES = ["monthly", "quarterly", "semiannual", "annual"]


def task_pull_goyal():
    """Download and parse Goyal's predictor workbook (no credentials needed).

    The workbook is pulled in full, so it does not depend on START_DATE/END_DATE
    and changing the sample does not re-download it.
    """
    return {
        "actions": ["python ./src/pull_goyal.py"],
        "file_dep": ["./src/pull_goyal.py"],
        "targets": [
            DATA_DIR / "goyal_predictor_data.xlsx",
            DATA_DIR / "goyal_predictor_data_vintage.json",
            *[DATA_DIR / f"goyal_{freq}.parquet" for freq in GOYAL_FREQUENCIES],
        ],
        "clean": True,
    }


def task_build_panel_G():
    """Build Panel G (Goyal's data) at every frequency, plus the Finance 1 panel.

    The panels are cut to [START_DATE, END_DATE], so the task reruns when
    settings.py changes or when either date changes through .env or an
    environment variable. The build refuses to write a panel that breaks the
    contract (gaps or missing values), e.g. if START_DATE is before 1947.
    """
    sample = {"START_DATE": str(config("START_DATE")), "END_DATE": str(config("END_DATE"))}
    return {
        "actions": ["python ./src/build_predictors.py"],
        "uptodate": [config_changed(sample)],
        "file_dep": [
            "./src/settings.py",
            "./src/pull_goyal.py",
            "./src/aggregate.py",
            "./src/build_predictors.py",
            *[DATA_DIR / f"goyal_{freq}.parquet" for freq in GOYAL_FREQUENCIES],
        ],
        "targets": [
            *[DATA_DIR / f"panel_G_{freq}.parquet" for freq in PANEL_FREQUENCIES],
            DATA_DIR / "finance1_panel_G.parquet",
        ],
        "clean": True,
    }


def task_pull_fred_predictors():
    """Pull the FRED series for the rebuilt predictors (no API key needed).

    The pull window follows START_DATE/END_DATE, so it reruns when they change.
    """
    sample = {"START_DATE": str(config("START_DATE")), "END_DATE": str(config("END_DATE"))}
    return {
        "actions": ["python ./src/pull_fred_predictors.py"],
        "uptodate": [config_changed(sample)],
        "file_dep": ["./src/settings.py", "./src/pull_fred_predictors.py"],
        "targets": [
            DATA_DIR / f"fred_{freq}.parquet" for freq in ["monthly", "quarterly", "annual"]
        ],
        "clean": True,
    }


def task_pull_shiller():
    """Pull Shiller's ie_data.xls (D and E for Panel R; P for the cross-check).

    The whole file is pulled, so it does not depend on START_DATE/END_DATE.
    """
    return {
        "actions": ["python ./src/pull_shiller.py"],
        "file_dep": ["./src/pull_shiller.py", "./src/pull_goyal.py"],
        "targets": [
            DATA_DIR / "shiller_ie_data.xls",
            DATA_DIR / "shiller_ie_data_vintage.json",
            DATA_DIR / "shiller.parquet",
        ],
        "clean": True,
    }


CRSP_FILES = [
    "crsp_sp500_monthly",
    "crsp_sp500_daily",
    "crsp_treasury_monthly",
    "crsp_nyse_monthly",
]


def task_pull_crsp():
    """Pull the CRSP index, Treasury and NYSE series from WRDS (needs WRDS_USERNAME).

    The pull window follows START_DATE/END_DATE, so it reruns when they change.
    """
    sample = {"START_DATE": str(config("START_DATE")), "END_DATE": str(config("END_DATE"))}
    return {
        "actions": ["python ./src/pull_crsp.py"],
        "uptodate": [config_changed(sample)],
        "file_dep": ["./src/settings.py", "./src/pull_crsp.py"],
        "targets": [DATA_DIR / f"{name}.parquet" for name in CRSP_FILES],
        "clean": True,
        # Without a saved password the wrds package asks for the username and offers
        # to create .pgpass with input(), which writes to stdout. doit captures stdout
        # by default, so those prompts would be invisible and the task would seem to hang.
        "verbosity": 2,
    }


def task_build_panel_R():
    """Build Panel R (rebuilt from CRSP, FRED, Shiller) at every frequency, plus Finance 1.

    b/m, eqis and dfr are copied from Panel G, so Panel G is a dependency.
    """
    sample = {"START_DATE": str(config("START_DATE")), "END_DATE": str(config("END_DATE"))}
    return {
        "actions": ["python ./src/build_predictors.py R"],
        "uptodate": [config_changed(sample)],
        "file_dep": [
            "./src/settings.py",
            "./src/aggregate.py",
            "./src/build_predictors.py",
            "./src/rebuild_inputs.py",
            *[DATA_DIR / f"{name}.parquet" for name in CRSP_FILES],
            *[DATA_DIR / f"fred_{f}.parquet" for f in ["monthly", "quarterly", "annual"]],
            DATA_DIR / "shiller.parquet",
            DATA_DIR / "goyal_monthly.parquet",
            *[DATA_DIR / f"panel_G_{freq}.parquet" for freq in PANEL_FREQUENCIES],
            DATA_DIR / "finance1_panel_G.parquet",
        ],
        "targets": [
            *[DATA_DIR / f"panel_R_{freq}.parquet" for freq in PANEL_FREQUENCIES],
            DATA_DIR / "finance1_panel_R.parquet",
        ],
        "clean": True,
    }


###############################################################
## Finance 1 replication: Table 2 row (Appendix B)
###############################################################
## The long runs are opt-in, like the Monte Carlo's: their results are committed
## (finance1_files.py lists them, and says why Panel R's forecasts are not).
import finance1_files  # from ./src, which the top of this file puts on the path


def task_run_finance1():
    """Finance 1 on one panel, 1965-2021: every model under 50 seeds, and the robustness rows.

    Opt-in: the results are committed, so these tasks do nothing while their
    targets exist (no file_dep and uptodate True on purpose, as for the Monte
    Carlo: with a file_dep a fresh clone has no doit record and would rerun
    them). To rerun on purpose: ``doit -a run_finance1:G`` (Goyal's data, no
    WRDS needed) or ``doit -a run_finance1:R`` (needs Panel R, so the WRDS
    pulls); about 55 and 45 minutes on 8 cores, mostly the random forest. Panel
    R's forecasts are written to OUTPUT_DIR and never committed (their target
    comes from CRSP), so they are not a target here.
    """
    minutes = {"G": 55, "R": 45}  # the last full runs, on 8 cores
    for panel in finance1_files.PANELS:
        committed = [finance1_files.results(panel), finance1_files.robustness(panel)]
        if panel in finance1_files.COMMITTED_FORECAST_PANELS:
            committed.append(finance1_files.forecasts(panel))
        about = f"about {minutes[panel]} minutes on 8 cores"
        yield {
            "name": panel,
            "doc": f"Rerun Finance 1 on Panel {panel} ({about})",
            "actions": [f"python ./src/run_finance1.py --panels {panel}"],
            "uptodate": [True],
            "targets": committed,
        }


def task_finance1_exhibits():
    """Table B1 (our row next to the paper's), its robustness rows, and Figure B1.

    Built from the committed results, so a clean clone needs neither the long runs
    nor WRDS.
    """
    return {
        "actions": ["python ./src/finance1_exhibits.py"],
        "file_dep": [
            "./src/finance1_exhibits.py",
            "./src/finance1_files.py",
            *[finance1_files.results(panel) for panel in finance1_files.PANELS],
            *[finance1_files.robustness(panel) for panel in finance1_files.PANELS],
            finance1_files.forecasts("G"),  # Figure B1 is drawn on Panel G
        ],
        "targets": [
            OUTPUT_DIR / "table_b1.tex",
            OUTPUT_DIR / "table_b1.csv",
            OUTPUT_DIR / "table_b1_robustness.tex",
            OUTPUT_DIR / "table_b1_robustness.csv",
            OUTPUT_DIR / "figure_b1.html",
            OUTPUT_DIR / "figure_b1.png",
        ],
        "clean": True,
    }


###############################################################
## Update: Finance 1 on Panel R through the latest year (Appendix C, Part II)
###############################################################
def task_run_update():
    """Extend the Panel R forecasts from 2021 to the last year in Panel R (END_DATE).

    Opt-in like run_finance1: the update's R2oos, with the year it ends in, and
    Figure C2's cumulative gains are committed, so this task does nothing while
    those files exist. ``doit -a run_update`` reruns it, after ``doit -a
    run_finance1:R`` has written the Panel R forecasts it extends; both need the
    WRDS pulls. The 1965-2021 forecasts are reused, so only the new years are
    computed. A new END_DATE therefore takes this rerun on purpose; the update's
    forecasts go to OUTPUT_DIR and are never committed (their target comes from
    CRSP).
    """
    return {
        "actions": ["python ./src/run_update.py"],
        "uptodate": [True],
        "targets": finance1_files.update_files(),
    }


def task_update_exhibits():
    """Table C2 (the Finance 1 row three ways), the verdict and Figure C2.

    All three are built from committed files: the R2oos of the replication and of
    the update, and, for Figure C2, the update's cumulative gains. A clean clone
    therefore needs neither the update's forecasts nor WRDS.
    """
    yield {
        "name": "table_c2",
        "doc": "Table C2 and the verdict, from committed R2oos",
        "actions": ["python ./src/finance1_exhibits.py update"],
        "file_dep": [
            "./src/finance1_exhibits.py",
            "./src/finance1_files.py",
            *[finance1_files.results(panel) for panel in finance1_files.PANELS],
            finance1_files.update_results(),
        ],
        "targets": [
            OUTPUT_DIR / "table_c2.tex",
            OUTPUT_DIR / "table_c2.csv",
            OUTPUT_DIR / "update_verdict.txt",
        ],
        "clean": True,
    }
    yield {
        "name": "figure_c2",
        "doc": "Figure C2, from the update's committed cumulative gains",
        "actions": ["python ./src/finance1_exhibits.py figure_c2"],
        "file_dep": [
            "./src/finance1_exhibits.py",
            "./src/finance1_files.py",
            *finance1_files.update_files(),
        ],
        "targets": [OUTPUT_DIR / "figure_c2.html", OUTPUT_DIR / "figure_c2.png"],
        "clean": True,
    }


def task_finance1_numbers():
    """The numbers of Section 3 and Appendix C, and a check of their statements.

    Built from the committed results (finance1_files.py), so a clean clone needs
    neither the long runs nor WRDS.
    """
    return {
        "actions": ["python ./src/finance1_numbers.py"],
        "file_dep": [
            "./src/finance1_numbers.py",
            "./src/finance1_exhibits.py",
            "./src/finance1_files.py",
            "./src/write_latex_numbers.py",
            "./src/run_finance1.py",
            "./src/run_finance1_rules.py",
            "./src/models.py",
            "./src/build_predictors.py",
            *finance1_files.replication_files(),
            *finance1_files.update_files(),
        ],
        "targets": [OUTPUT_DIR / "finance1_numbers.tex"],
        "clean": True,
    }


def task_run_finance1_rules():
    """Diagnostics of the two Finance 1 rules fixed in advance (report, Appendix C).

    The forest scored with 500 CV trees instead of 50, and the networks' CV
    choices on a wider lambda grid, with the robustness run that rule 4 calls
    for. Opt-in like run_finance1: the results are committed, and
    ``doit -a run_finance1_rules`` reruns them (about 50 minutes, almost all of
    it the forest). One task for both panels, because rule 4 pools their
    choices; it needs Panel R, so the WRDS pulls.
    """
    return {
        "actions": ["python ./src/run_finance1_rules.py"],
        "uptodate": [True],
        "targets": [
            finance1_files.rf_cv_trees(),
            finance1_files.nn_wide_grid(),
            finance1_files.nn_centred(),
        ],
    }


def task_validate_data():
    """Table C1 and Figure C1: Panel R reconciled with Goyal (Appendix C.3).

    The thresholds come from src/test_data_validation.py, so it is a dependency.
    """
    return {
        "actions": ["python ./src/validate_data.py"],
        "file_dep": [
            "./src/validate_data.py",
            "./src/test_data_validation.py",
            "./src/build_predictors.py",
            *[DATA_DIR / f"panel_{p}_monthly.parquet" for p in ["G", "R"]],
            *[DATA_DIR / f"finance1_panel_{p}.parquet" for p in ["G", "R"]],
        ],
        "targets": [
            DATA_DIR / "table_C1.parquet",
            DATA_DIR / "figure_C1_data.parquet",
            OUTPUT_DIR / "table_C1.tex",
            OUTPUT_DIR / "figure_C1.png",
            OUTPUT_DIR / "figure_C1.html",
            OUTPUT_DIR / "figure_C1_caption.tex",
        ],
        "clean": True,
    }


def task_data_numbers():
    """In-text numbers of the report's Data and update section (data_numbers.tex).

    Frozen thresholds and the OLS anchor come from the two test files, so they are
    dependencies too.
    """
    return {
        "actions": ["python ./src/make_data_numbers.py"],
        "file_dep": [
            "./src/make_data_numbers.py",
            "./src/write_latex_numbers.py",
            "./src/test_data_validation.py",
            "./src/test_build_predictors.py",
            DATA_DIR / "table_C1.parquet",
            DATA_DIR / "panel_R_monthly.parquet",
            DATA_DIR / "finance1_panel_G.parquet",
            DATA_DIR / "goyal_monthly.parquet",
            DATA_DIR / "fred_monthly.parquet",
            DATA_DIR / "crsp_sp500_monthly.parquet",
            DATA_DIR / "crsp_treasury_monthly.parquet",
        ],
        "targets": [OUTPUT_DIR / "data_numbers.tex"],
        "clean": True,
    }


## Notebooks run by doit and published on the ChartBook site. Add an entry per
## notebook: {"path": ..., "file_dep": [data it reads], "targets": [...]}.
notebook_tasks = {
    "04_data_tour.ipynb.py": {
        "path": "./src/04_data_tour.ipynb.py",
        "file_dep": [
            "./src/build_predictors.py",
            "./src/validate_data.py",
            "./src/test_data_validation.py",
            *[DATA_DIR / f"panel_{p}_{f}.parquet" for p in ["G", "R"]
              for f in ["monthly", "quarterly", "semiannual", "annual"]],
            *[DATA_DIR / f"finance1_panel_{p}.parquet" for p in ["G", "R"]],
            DATA_DIR / "table_C1.parquet",
            OUTPUT_DIR / "figure_C1.png",
            # Section 8.1 (Finance 1): runs OLS live and reads the committed R2oos
            "./src/expanding_window.py",
            "./src/models.py",
            "./src/run_finance1.py",
            "./src/run_update.py",
            "./src/finance1_exhibits.py",
            "./src/finance1_files.py",
            *[finance1_files.results(panel) for panel in finance1_files.PANELS],
            finance1_files.update_results(),
            # Section 8.2 (Monte Carlo): reads the committed draws, never reruns them;
            # it also uses expanding_window.py and run_finance1.py, listed above
            "./src/simulate_dgp.py",
            "./src/monte_carlo_exhibits.py",
            "./src/make_monte_carlo_numbers.py",
            "./src/test_monte_carlo_tolerances.py",
            MC_GLMNET_DRAWS,
            # Section 8.3 (extension)
            "./src/run_extension.py",
            "./src/extension_exhibits.py",
            OUTPUT_DIR / "extension_results_G.parquet",
            OUTPUT_DIR / "extension_diagnostics_G.parquet",
            OUTPUT_DIR / "figure_c3_extension.png",
        ],  # fmt: skip
        "targets": [],
    },
}


# fmt: off
def task_run_notebooks():
    """Preps the notebooks for presentation format.
    Execute notebooks if the script version of it has been changed.
    """
    for notebook in notebook_tasks:
        pyfile_path = Path(notebook_tasks[notebook]["path"])
        notebook_path = pyfile_path.with_suffix("")  # strips .py, leaves .ipynb
        notebook_name = notebook_path.stem  # e.g. "01_example_notebook_interactive"
        yield {
            "name": notebook,
            "actions": [
                """python -c "import sys; from datetime import datetime; print(f'Start """ + notebook + """: {datetime.now()}', file=sys.stderr)" """,
                f"jupytext --to notebook --output {notebook_path} {pyfile_path}",
                jupyter_execute_notebook(notebook_path),
                jupyter_to_html(notebook_path),
                mv(notebook_path, OUTPUT_DIR),
                """python -c "import sys; from datetime import datetime; print(f'End """ + notebook + """: {datetime.now()}', file=sys.stderr)" """,
            ],
            "file_dep": [
                pyfile_path,
                *notebook_tasks[notebook]["file_dep"],
            ],
            "targets": [
                OUTPUT_DIR / f"{notebook_name}.html",
                *notebook_tasks[notebook]["targets"],
            ],
            "clean": True,
        }
# fmt: on

sphinx_targets = [
    "./docs/index.html",
]


def task_build_chartbook_site():
    """Compile Sphinx Docs"""
    notebook_scripts = [
        Path(notebook_tasks[notebook]["path"])
        for notebook in notebook_tasks
    ]
    file_dep = [
        "./README.md",
        "./chartbook.toml",
        *notebook_scripts,
        *sorted(Path("./docs_src").rglob("*.md")),
        # The charts the site shows (chartbook.toml); listing them makes doit
        # build them first and rebuild the site when they change.
        OUTPUT_DIR / "figure_c3_extension.html",
        OUTPUT_DIR / "figure_c4_extension.html",
    ]

    return {
        "actions": [
            "chartbook docs build -f",
        ],  # Use docs as build destination
        "targets": sphinx_targets,
        "file_dep": file_dep,
        "task_dep": [
            "run_notebooks",
        ],
        "clean": True,
    }

def no_data_newer_than(target):
    """doit ``uptodate`` check: False once any built parquet is newer than ``target``.

    The data tests read the panels and results that doit builds, so they must rerun
    when those change, not only when the code does. A plain file_dep on the panels
    would not do: Panel R needs WRDS, and without it doit would skip every test. doit
    evaluates this check after the tasks defined above have run, so it sees the
    files they just rebuilt.

    It is a heuristic on modification times: copying files with new timestamps
    reruns the tests needlessly, and restoring an older parquet does not rerun them
    (``doit forget run_pytest`` does).
    """

    def check():
        target_path = Path(target)
        if not target_path.exists():
            return False
        built_at = target_path.stat().st_mtime
        data = [*Path(DATA_DIR).glob("*.parquet"), *Path(OUTPUT_DIR).glob("*.parquet")]
        return all(path.stat().st_mtime <= built_at for path in data)

    return check


def task_run_pytest():
    """Run pytest and save results to OUTPUT_DIR. Reruns when code or built data change."""
    src_py_files = list(Path("./src").glob("*.py"))
    test_output = OUTPUT_DIR / "pytest_results.xml"

    def run_pytest():
        import subprocess

        # Replication tests compare our results with the paper; they run in
        # task_replication_check, where a failure is reported, not raised.
        result = subprocess.run(
            ["pytest", "-m", "not replication", f"--junitxml={test_output}"],
        )
        if result.returncode != 0:
            # Remove the XML so doit won't consider the target up-to-date
            Path(test_output).unlink(missing_ok=True)
            raise RuntimeError(f"pytest failed with exit code {result.returncode}")

    return {
        "actions": [run_pytest],
        "targets": [test_output],
        "file_dep": src_py_files,
        "uptodate": [no_data_newer_than(test_output)],
        "clean": True,
        "verbosity": 2,
    }


def task_replication_check():
    """Compare our Monte Carlo results with the paper's Table 1 and report the outcome.

    A cell outside the tolerance fixed before the run is a finding about the
    replication (it is also marked in Table A1), not an error in the code, so it is
    reported and does not fail the pipeline. The task does fail if the replication
    tests themselves break (collection error, errored test), and it says "NOT
    CHECKED" when the Monte Carlo output is missing and every test was skipped.
    """
    test_output = OUTPUT_DIR / "replication_results.xml"

    def run_replication_tests():
        import subprocess

        from replication_report import summarize_replication_run

        result = subprocess.run(
            ["pytest", "-m", "replication", f"--junitxml={test_output}"],
        )
        # Raises if the run itself broke (collection error, errored test); a cell
        # outside the tolerance and a run where everything was skipped are
        # reported apart (see src/replication_report.py).
        print(summarize_replication_run(result.returncode, test_output))

    return {
        "actions": [run_replication_tests],
        # The Monte Carlo draws must exist before they are compared with the paper.
        "task_dep": ["monte_carlo"],
        "verbosity": 2,
    }


###############################################################
## Extension workstream (README, Extension; design B)
###############################################################

## Panels the extension runs on: Goyal's data (the headline) and our rebuilt data (a
## robustness check, which needs the WRDS pulls). The code is the same for both panels.
EXTENSION_PANELS = ["G", "R"]


def task_run_extension():
    """Extension: Ridge vs. Lasso at monthly, quarterly, semi-annual and annual frequency.

    Reruns when the extension code or a panel it reads changes. A new END_DATE
    rebuilds the panels, which reruns this task; config_changed makes that explicit.
    """
    sample = {"START_DATE": str(config("START_DATE")), "END_DATE": str(config("END_DATE"))}
    for panel in EXTENSION_PANELS:
        yield {
            "name": panel,
            "actions": [f"python ./src/run_extension.py {panel}"],
            "uptodate": [config_changed(sample)],
            "file_dep": [
                "./src/settings.py",
                "./src/build_predictors.py",
                "./src/penalized.py",
                "./src/inference.py",
                "./src/run_extension.py",
                *[DATA_DIR / f"panel_{panel}_{freq}.parquet" for freq in PANEL_FREQUENCIES],
            ],
            "targets": [
                OUTPUT_DIR / f"extension_{kind}_{panel}.parquet"
                for kind in ("forecasts", "results", "diagnostics")
            ],
            "clean": True,
        }


def task_extension_exhibits():
    """Extension exhibits: Table C3, Figures C3 and C4, and the numbers Section 5 prints."""
    for panel in EXTENSION_PANELS:
        suffix = "" if panel == "G" else f"_{panel}"
        yield {
            "name": panel,
            "actions": [f"python ./src/extension_exhibits.py {panel}"],
            "file_dep": [
                "./src/extension_exhibits.py",
                "./src/run_extension.py",
                "./src/write_latex_numbers.py",
                OUTPUT_DIR / f"extension_results_{panel}.parquet",
                OUTPUT_DIR / f"extension_diagnostics_{panel}.parquet",
                *[DATA_DIR / f"panel_{panel}_{freq}.parquet" for freq in PANEL_FREQUENCIES],
            ],
            "targets": [
                OUTPUT_DIR / f"table_c3_extension{suffix}.tex",
                OUTPUT_DIR / f"figure_c3_extension{suffix}.png",
                OUTPUT_DIR / f"figure_c4_extension{suffix}.png",
                OUTPUT_DIR / f"figure_c3_extension{suffix}.html",
                OUTPUT_DIR / f"figure_c4_extension{suffix}.html",
                OUTPUT_DIR / f"extension_numbers{suffix}.tex",
            ],
            "clean": True,
        }


###############################################################
## Monte Carlo workstream: Figure 5 / Table 1 (Appendix A)
###############################################################

MC_NUMBERS = OUTPUT_DIR / "monte_carlo_numbers.tex"

# Both runs are always built: their draws are committed in data_manual/, so a clean
# clone has them and needs neither R nor the 40-minute run.
MC_RUNS = ["python", "glmnet"]


def mc_exhibit_files(runs):
    """Figure, table and CSV that make_figure_a1.py and make_table_a1.py write."""
    return [
        *[OUTPUT_DIR / f"figure_a1_{run}.png" for run in runs],
        *[
            OUTPUT_DIR / f"table_a1_{run}.{extension}"
            for run in runs
            for extension in ("tex", "csv")
        ],
    ]


def run_glmnet_if_available():
    """Run the glmnet Monte Carlo, or say it is skipped when R or glmnet is missing.

    Not an error: the Python run and everything built from it still work, and the
    report prints placeholders where the glmnet exhibits would go.
    """
    import subprocess

    from run_monte_carlo_glmnet import glmnet_available

    if not glmnet_available():
        print(
            "R with the glmnet package was not found: skipping the glmnet Monte Carlo. "
            "Install it with install.packages('glmnet') to produce it."
        )
        return True
    result = subprocess.run([sys.executable, "./src/run_monte_carlo_glmnet.py"])
    return result.returncode == 0


def task_monte_carlo():
    """Monte Carlo of Figure 5 / Table 1: 1,000 replications for each of three panels.

    Opt-in: the draws are committed, so these tasks do nothing while their targets
    exist (no file_dep and uptodate True on purpose: with a file_dep a fresh clone has
    no doit record and would rerun the 40 minutes). To rerun on purpose:
    ``doit -a monte_carlo:python`` or ``doit -a monte_carlo:glmnet``. A seed that
    differs from the one in the draws is caught by a test, not by doit.
    """
    yield {
        "name": "python",
        "doc": "Rerun the Monte Carlo with our Python implementation (about 40 minutes on 10 cores)",
        "actions": ["python ./src/run_monte_carlo.py"],
        "uptodate": [True],
        "targets": [MC_PYTHON_DRAWS],
    }
    yield {
        "name": "glmnet",
        "doc": "Rerun the same draws and folds with the real glmnet through R (needs R and glmnet)",
        "actions": [run_glmnet_if_available],
        "uptodate": [True],
        "targets": [MC_GLMNET_DRAWS],
        "verbosity": 2,  # show the message when R or glmnet is missing
    }


def task_monte_carlo_exhibits():
    """Figure A1 and Table A1 (replication of Figure 5 and Table 1), from the saved draws."""
    draws = {"python": MC_PYTHON_DRAWS, "glmnet": MC_GLMNET_DRAWS}
    return {
        "actions": ["python ./src/make_figure_a1.py", "python ./src/make_table_a1.py"],
        "file_dep": [
            "./src/settings.py",
            "./src/monte_carlo_exhibits.py",
            "./src/write_latex_numbers.py",
            "./src/test_monte_carlo_tolerances.py",
            "./src/make_figure_a1.py",
            "./src/make_table_a1.py",
            *[draws[run] for run in MC_RUNS],
        ],
        "targets": mc_exhibit_files(MC_RUNS),
        "clean": True,
    }


def task_monte_carlo_numbers():
    """Write every in-text number of the Monte Carlo section as LaTeX commands."""
    draws = {"python": MC_PYTHON_DRAWS, "glmnet": MC_GLMNET_DRAWS}
    return {
        "actions": ["python ./src/make_monte_carlo_numbers.py"],
        "file_dep": [
            "./src/settings.py",
            "./src/monte_carlo_exhibits.py",
            "./src/write_latex_numbers.py",
            "./src/test_monte_carlo_tolerances.py",
            "./src/make_monte_carlo_numbers.py",
            "./src/alpha_star_diagnostic.py",
            OUTPUT_DIR / "alpha_star_diagnostic.csv",
            *[draws[run] for run in MC_RUNS],
        ],
        "targets": [MC_NUMBERS],
        "clean": True,
    }


def task_alpha_star_diagnostic():
    """Theory check of Figure 5 (Appendix A.6, item 4): Ridge at the optimal fixed tuning.

    Fits the paper's Ridge at lambda_opt / tau on the same samples as the Monte Carlo and
    writes where Delta is centered next to Theorem 2's limit alpha*. A diagnostic, not a
    pass/fail test. Takes about ten seconds.
    """
    return {
        "actions": ["python ./src/alpha_star_diagnostic.py"],
        "file_dep": [
            "./src/settings.py",
            "./src/simulate_dgp.py",
            "./src/run_monte_carlo.py",
            "./src/alpha_star_diagnostic.py",
        ],
        "targets": [OUTPUT_DIR / "alpha_star_diagnostic.csv"],
        "clean": True,
    }


###############################################################
## Report
###############################################################

## Generated files the report includes. Each owner adds theirs when the task
## that writes them is in dodo.py, so the report recompiles when they change.
REPORT_INPUTS = [
    MC_NUMBERS,
    *mc_exhibit_files(MC_RUNS),
    OUTPUT_DIR / "finance1_numbers.tex",
    OUTPUT_DIR / "table_b1.tex",
    OUTPUT_DIR / "figure_b1.png",
    OUTPUT_DIR / "table_b1_robustness.tex",
    OUTPUT_DIR / "table_c2.tex",
    OUTPUT_DIR / "figure_c2.png",
    OUTPUT_DIR / "data_numbers.tex",
    OUTPUT_DIR / "table_C1.tex",
    OUTPUT_DIR / "figure_C1.png",
    OUTPUT_DIR / "figure_C1_caption.tex",
    OUTPUT_DIR / "extension_numbers.tex",
    OUTPUT_DIR / "extension_numbers_R.tex",
    OUTPUT_DIR / "table_c3_extension.tex",
    OUTPUT_DIR / "figure_c3_extension.png",
    OUTPUT_DIR / "figure_c4_extension.png",
    OUTPUT_DIR / "table_c3_extension_R.tex",
    OUTPUT_DIR / "figure_c3_extension_R.png",
    OUTPUT_DIR / "figure_c4_extension_R.png",
]


def task_compile_report():
    """Compile reports/report.tex to reports/report.pdf with latexmk and XeLaTeX.

    The report reads generated files from _output/ (relative to reports/). A file
    not generated yet prints a placeholder instead of failing the build.
    """
    return {
        "actions": [
            "latexmk -xelatex -halt-on-error -interaction=nonstopmode -cd ./reports/report.tex",
            "latexmk -c -cd ./reports/report.tex",  # remove auxiliary files, keep the PDF
        ],
        "file_dep": ["./reports/report.tex", *REPORT_INPUTS],
        "targets": ["./reports/report.pdf"],
        "clean": True,
    }
