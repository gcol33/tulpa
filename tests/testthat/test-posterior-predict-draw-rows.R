# A dispersion sampled with the chain is read at the draw row each replicate
# came from, at the training rows and at new rows alike. A Polya-Gamma Gibbs
# negative-binomial field fit samples its size `r` (`$phi_draws`); at new rows
# its linear predictor is drawn through the field source, whose cells are the
# chain's stored rows, and the replicates take each row's own `r`.

skip_on_cran()

test_that("a Gibbs field fit pairs each replicate with its draw's dispersion at newdata", {
  set.seed(4)
  W <- rook_adj(4L, 4L)
  ar <- data.frame(region = rep(seq_len(16), each = 4L), x = rnorm(64))
  ar$yc <- rnbinom(64, mu = exp(0.3 + 0.5 * ar$x), size = 2)
  sc <- spatial_car(W, level = "group", group_var = "region")
  fit <- suppressWarnings(tulpa(
    yc ~ x + spatial(region), data = ar, family = "neg_binomial_2",
    mode = "gibbs", spatial = sc,
    control = list(n_iter = 120L, warmup = 60L, seed = 1L)))
  expect_gt(stats::sd(fit$phi_draws), 0)

  nd <- ar[c(5, 1, 9), ]
  for (newdata in list(NULL, nd)) {
    set.seed(2)
    eta <- tulpa:::.tulpa_eta_draws(fit, newdata = newdata, ndraws = 25L,
                                    re_form = NULL)
    rows <- attr(eta, "draw_rows")
    expect_length(rows, nrow(eta))
    proc <- tulpa:::.tulpa_response_process(fit, "posterior_predict")
    phi <- tulpa:::.tulpa_phi_draws(fit, proc, attr(eta, "cells"), nrow(eta),
                                    rows = rows)
    expect_equal(phi, unname(fit$phi_draws[rows]))
  }

  # The rows travel to the replicates: each replicate's draw is the one
  # .response_sample() gets with that row's size.
  seen <- NULL
  testthat::local_mocked_bindings(
    .response_sample = function(eta, logit_zi, family, n_trials = NULL,
                                phi = 1, phi2 = NULL, bounds = NULL) {
      seen <<- c(seen, phi)
      rep(0, length(eta))
    })
  posterior_predict(fit, newdata = nd, ndraws = 25L, seed = 3)
  expect_gt(length(unique(seen)), 1L)
  expect_true(all(seen %in% fit$phi_draws))
})
