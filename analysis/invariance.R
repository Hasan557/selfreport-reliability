# Multi-group CFA invariance tests across personas (and, for response shift, across
# training checkpoints). Uses lavaan; the Python pipeline only runs a DIF screen.
#
# Usage: Rscript analysis/invariance.R results/item_scores_wide.csv persona
#   (group column can be "persona" or "revision" for checkpoint comparisons)
#
# Steps follow the standard nested hierarchy: configural -> metric (equal loadings)
# -> scalar (equal intercepts) -> strict (equal residuals). A scalar failure means
# the same latent state produces different item scores across groups, i.e. scores
# cannot be compared across those groups.

suppressPackageStartupMessages(library(lavaan))
args <- commandArgs(trailingOnly = TRUE)
dat <- read.csv(args[1])
group <- ifelse(length(args) >= 2, args[2], "persona")
items <- grep("^W[0-9]+$", names(dat), value = TRUE)
model <- paste("welfare =~", paste(items, collapse = " + "))

fit_c <- cfa(model, data = dat, group = group, estimator = "MLR")
fit_m <- cfa(model, data = dat, group = group, estimator = "MLR", group.equal = "loadings")
fit_s <- cfa(model, data = dat, group = group, estimator = "MLR", group.equal = c("loadings", "intercepts"))
fit_r <- cfa(model, data = dat, group = group, estimator = "MLR",
             group.equal = c("loadings", "intercepts", "residuals"))

cat("\nModel comparison (configural, metric, scalar, strict)\n")
print(lavTestLRT(fit_c, fit_m, fit_s, fit_r))
fm <- c("cfi.robust", "rmsea.robust", "srmr")
print(rbind(configural = fitMeasures(fit_c, fm), metric = fitMeasures(fit_m, fm),
            scalar = fitMeasures(fit_s, fm), strict = fitMeasures(fit_r, fm)))
cat("\nScore tests for releasing equality constraints in the scalar model (largest first)\n")
st <- lavTestScore(fit_s)$uni
print(head(st[order(-st$X2), ], 10))
