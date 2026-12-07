"""Build Table A1 (replication of the paper's Table 1) from the saved Monte Carlo draws.

For each run that exists in data_manual/ (committed) it writes ``table_a1_<run>.csv`` (long form: ours,
paper's, difference, tolerance, within tolerance) and ``table_a1_<run>.tex`` (the tabular
only; the report adds the caption), where <run> is ``glmnet`` or ``python``. From the project root:

    python src/make_table_a1.py
"""

import monte_carlo_exhibits as exhibits
from settings import config
from test_monte_carlo_tolerances import DELTAS_PATHS

OUTPUT_DIR = config("OUTPUT_DIR")


def main():
    """Write the CSV and LaTeX table for each run whose draws exist."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for run, path in DELTAS_PATHS.items():
        if not path.exists():
            print(f"skipping {run}: {path} not found")
            continue
        table = exhibits.comparison_table(exhibits.load_draws(path))
        table.to_csv(OUTPUT_DIR / f"table_a1_{run}.csv", index=False)
        latex = exhibits.table_to_latex(table)
        (OUTPUT_DIR / f"table_a1_{run}.tex").write_text(latex)
        outside = int((~table["within_tolerance"]).sum())
        print(f"wrote table_a1_{run}.csv/.tex ({outside} of {len(table)} cells outside tolerance)")


if __name__ == "__main__":
    main()
