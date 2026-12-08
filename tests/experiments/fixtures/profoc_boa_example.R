# H77, test 6 of docs/results/plants_boa.md: the worked example of profoc 1.3.4.
# Run (R 4.4.1, profoc 1.3.4 from the CRAN tarball, sha256 in the test docstring):
#   docker run --rm -v "$PWD/tests/experiments/fixtures:/out" profoc134 \
#     Rscript /out/profoc_boa_example.R
# Writes profoc_boa_inputs.csv (t, y, p, k, x) and profoc_boa_weights.csv (t, p, k, w;
# t = 0 are the initial weights, row t the weights used to predict step t + 1).
stopifnot(packageVersion("profoc") == "1.3.4")
library(profoc)
set.seed(20261021)
T <- 60
K <- 5
tau <- c(0.1, 0.5, 0.9)
y <- 10 + 3 * sin(seq_len(T) / 5) + rnorm(T)
b <- c(-1, 0, 0.5, 1.5, 0.2)
s <- c(1, 1.3, 0.8, 1.6, -1.2) # the fifth expert's quantiles are reversed (crossing)
experts <- array(NA_real_, dim = c(T, length(tau), K))
for (k in seq_len(K)) {
  for (p in seq_along(tau)) {
    experts[, p, k] <- y + b[k] + s[k] * qnorm(tau[p]) + rnorm(T, sd = 0.7)
  }
}
fit <- online(
  y = matrix(y), experts = experts, tau = tau,
  method = "boa", loss_function = "quantile", loss_gradient = TRUE,
  forget_regret = 0, fixed_share = 0, gamma = 1, trace = FALSE
)
w <- fit$weights # (T + 1) x D x P x K
f <- function(v) sprintf("%.17g", v)
inp <- expand.grid(t = seq_len(T), p = seq_along(tau), k = seq_len(K))
inp$y <- f(y[inp$t])
inp$x <- f(experts[cbind(inp$t, inp$p, inp$k)])
write.csv(inp, "/out/profoc_boa_inputs.csv", row.names = FALSE, quote = FALSE)
out <- expand.grid(t = 0:T, p = seq_along(tau), k = seq_len(K))
out$w <- f(w[cbind(out$t + 1, 1, out$p, out$k)])
write.csv(out, "/out/profoc_boa_weights.csv", row.names = FALSE, quote = FALSE)
cat("sorted predictions:", sum(fit$predictions_got_sorted), "of", T, "\n")
