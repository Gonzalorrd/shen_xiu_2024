"""Build Figure A1 (replication of the paper's Figure 5) from the saved Monte Carlo draws.

One PNG per run that exists in data_manual/ (committed): ``figure_a1_glmnet.png`` (real glmnet, the
paper's solver) and ``figure_a1_python.png`` (our Python solver). Run the Monte Carlo
scripts first. From the project root:

    python src/make_figure_a1.py
"""

import monte_carlo_exhibits as exhibits
from settings import config
from test_monte_carlo_tolerances import DELTAS_PATHS

OUTPUT_DIR = config("OUTPUT_DIR")

TITLES = {
    "glmnet": "Relative prediction error, 1,000 Monte Carlo samples (glmnet)",
    "python": "Relative prediction error, 1,000 Monte Carlo samples (Python solver)",
}


def main():
    """Write one figure for each run whose draws exist."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for run, path in DELTAS_PATHS.items():
        if not path.exists():
            print(f"skipping {run}: {path} not found")
            continue
        target = OUTPUT_DIR / f"figure_a1_{run}.png"
        exhibits.make_figure(exhibits.load_draws(path), target, title=TITLES[run])
        print(f"wrote {target}")


if __name__ == "__main__":
    main()
