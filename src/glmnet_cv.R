# Cross-validated Ridge and Lasso with the real glmnet, for the Figure 5 replication.
#
# Called by run_monte_carlo_glmnet.py, never by hand. For each replication it reads
# X, y and the fold ids that Python wrote, runs cv.glmnet with glmnet's defaults
# (standardized predictors, fitted intercept, 100-point adaptive lambda path,
# CV-minimizing lambda) and writes back the coefficients at lambda.min.
#
# Usage: Rscript glmnet_cv.R <dir> <n_obs> <n_features> <n_replications>
#
# Files in <dir>:  X_<i>.bin  y_<i>.bin  fold_<i>.bin  (little-endian; X row-major)
# Output:          summary.csv                     (i, method, lambda_min, first, nnz)
#                  coef_ridge.bin, coef_lasso.bin  (n_replications x n_features, row-major)

suppressMessages(library(glmnet))

args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
n <- as.integer(args[2])
p <- as.integer(args[3])
n_rep <- as.integer(args[4])

read_doubles <- function(name, count) {
  readBin(file.path(dir, name), "double", n = count, endian = "little")
}

methods <- c(ridge = 0, lasso = 1)  # glmnet's alpha
coefs <- lapply(methods, function(a) matrix(0, n_rep, p))
rows <- list()

for (i in seq_len(n_rep) - 1) {
  x <- matrix(read_doubles(sprintf("X_%d.bin", i), n * p), n, p, byrow = TRUE)
  y <- read_doubles(sprintf("y_%d.bin", i), n)
  foldid <- readBin(file.path(dir, sprintf("fold_%d.bin", i)), "integer",
                    n = n, size = 4, endian = "little")
  for (method in names(methods)) {
    cv <- cv.glmnet(x, y, alpha = methods[[method]], foldid = foldid)
    beta <- as.numeric(coef(cv, s = "lambda.min"))[-1]  # drop the intercept
    coefs[[method]][i + 1, ] <- beta
    rows[[length(rows) + 1]] <- data.frame(
      i = i, method = method, lambda_min = cv$lambda.min,
      first = cv$lambda.min == cv$lambda[1], nnz = sum(beta != 0)
    )
  }
}

write.csv(do.call(rbind, rows), file.path(dir, "summary.csv"), row.names = FALSE)
for (method in names(methods)) {
  writeBin(as.vector(t(coefs[[method]])), file.path(dir, sprintf("coef_%s.bin", method)),
           endian = "little")
}
