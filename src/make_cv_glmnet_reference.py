"""Generate src/cv_glmnet_reference.json: cv.glmnet's CV curves on two small problems.

``test_penalized.py`` compares ``penalized.fit_cv`` with these stored curves, so CI
checks the fold procedure of ``cv.glmnet`` without needing R. Run this script by hand,
with R and glmnet installed, only to regenerate the file::

    python src/make_cv_glmnet_reference.py

Each problem gives X, y, the fold ids, and for Ridge and Lasso the lambda path and the
CV mean squared error that ``cv.glmnet(X, y, alpha=, foldid=)`` returns. Problem
"n_gt_p" has n = 60, p = 8; "n_lt_p" has n = 30, p = 40 (folds have fewer rows than
predictors, so glmnet uses lambda.min.ratio = 0.01). Recorded with glmnet 4.1.8.
"""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "cv_glmnet_reference.json"
R_SCRIPT = """
library(glmnet)
args <- commandArgs(trailingOnly = TRUE)
X <- as.matrix(read.csv(file.path(args[1], "X.csv"), header = FALSE))
y <- read.csv(file.path(args[1], "y.csv"), header = FALSE)[[1]]
foldid <- read.csv(file.path(args[1], "foldid.csv"), header = FALSE)[[1]]
for (alpha in c(0, 1)) {
  fit <- cv.glmnet(X, y, alpha = alpha, foldid = foldid)
  name <- if (alpha == 0) "ridge" else "lasso"
  write.csv(data.frame(lambda = fit$lambda, cvm = fit$cvm),
            file.path(args[1], paste0(name, ".csv")), row.names = FALSE)
}
"""


def reference(n_obs, n_features, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_obs, n_features)) * rng.uniform(0.5, 3, n_features) + 1
    beta = np.zeros(n_features)
    beta[:3] = [0.6, -0.4, 0.3]
    y = X @ beta + rng.normal(size=n_obs)
    foldid = rng.permutation(np.resize(np.arange(1, 11), n_obs))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        np.savetxt(tmp / "X.csv", X, delimiter=",", fmt="%.17g")
        np.savetxt(tmp / "y.csv", y, delimiter=",", fmt="%.17g")
        np.savetxt(tmp / "foldid.csv", foldid, delimiter=",", fmt="%d")
        subprocess.run(["Rscript", "-e", R_SCRIPT, str(tmp)], check=True)
        out = {"X": X.tolist(), "y": y.tolist(), "foldid": foldid.tolist()}
        for method in ("ridge", "lasso"):
            table = np.genfromtxt(tmp / f"{method}.csv", delimiter=",", names=True)
            out[method] = {"lambda": table["lambda"].tolist(), "cvm": table["cvm"].tolist()}
    return out


def main():
    problems = {"n_gt_p": reference(60, 8, 1), "n_lt_p": reference(30, 40, 2)}
    OUT.write_text(json.dumps(problems))


if __name__ == "__main__":
    main()
