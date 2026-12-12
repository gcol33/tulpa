
test_that("a zero-variance input gives a NaN statistic rather than an error", {
  set.seed(4)
  co <- cbind(runif(20), runif(20))
  expect_true(is.nan(moran_i(rep(1, 20), co)$statistic[["Moran's I"]]))
  expect_true(is.nan(durbin_watson(rep(1, 10))$statistic[["DW"]]))
})

test_that("pit_residuals() reads an n_obs x nsim simulation matrix", {
  set.seed(5)
  n    <- 50L
  nsim <- 200L
  y    <- rpois(n, 4)
  sims <- matrix(rpois(n * nsim, 4), nrow = n, ncol = nsim)

  pit <- pit_residuals(sims, observed = y)
  expect_length(pit, n)
  expect_true(all(pit >= 0 & pit <= 1))

  expect_error(pit_residuals(sims), "observed required")

  # test_uniformity() takes the PIT vector directly.
  h <- test_uniformity(pit)
  expect_s3_class(h, "htest")
  expect_true(h$p.value >= 0 && h$p.value <= 1)
})

test_that("PIT checks row alignment and supports unseeded randomisation", {
  sims <- matrix(1, 4L, 3L)
  expect_error(pit_residuals(sims, c(0, 1)), "one observed value per")
  expect_error(test_uniformity(sims, c(0, 1)), "one observed value per")
  expect_error(pit_residuals(sims[, FALSE, drop = FALSE], rep(1, 4)), "replicate")
  set.seed(42)
  expected <- runif(4)
  set.seed(42)
  expect_equal(pit_residuals(sims, rep(1, 4), seed = NULL), expected)
})

test_that("finite simulation PIT ranks agree with the draws-based SBC rank", {
  sims <- rbind(c(1, 2), c(0, 1), c(-2, -1))
  set.seed(7)
  u <- runif(3)
  expected <- (c(0, 0, 2) + u * c(1, 2, 1)) / 3
  set.seed(7)
  expect_equal(pit_residuals(sims, rep(0, 3), seed = NULL), expected)
  expect_equal(vapply(1:3, function(i) sbc_pit(sbc_draws(sims[i, ]), 0, u[i]),
                      numeric(1)), expected)
})

test_that("simulation tests use the rows and replicates actually returned", {
  fit <- structure(list(y = c(0, 2, 3, 4)), class = "diagnostic_fixture")
  sims <- cbind(c(0, 1, 1, 1), rep(1, 4), rep(2, 4))
  local_mocked_s3_method("simulate", "diagnostic_fixture",
                         function(object, ...) sims)
  for (f in list(test_outliers, test_dispersion, test_zero_inflation)) {
    expect_error(f(fit, observed = c(0, 1)), "one observed value per")
  }
  expected <- binom.test(2, 4, p = 2 / 4, alternative = "greater")
  expect_equal(test_outliers(fit, nsim = 250)$p.value, expected$p.value)
  z <- test_zero_inflation(fit)
  expect_equal(unname(z$parameter["expected zeros"]), 1 / 3)
  expect_equal(unname(z$statistic), 3)
  sims[,] <- 1
  expect_equal(unname(test_zero_inflation(fit)$statistic), Inf)
  expect_true(is.nan(test_zero_inflation(fit, observed = rep(1, 4))$statistic))
})

skip_on_cran_budget()
# Structural coverage for the residual diagnostics in R/diagnostics_sim.R.
# Every block is tier 1: the inputs are plain residual vectors, coordinate
# matrices and simulation matrices, so nothing here fits a model.

test_that("moran_i() and tulpa_variogram() reject coords that do not match the residuals", {
  skip_on_cran_budget()
  set.seed(1)
  r  <- rnorm(60)
  co <- cbind(runif(50), runif(50))

  expect_error(moran_i(r, co), "coords has 50 rows but residuals has length 60")
  expect_error(tulpa_variogram(r, co),
               "coords has 50 rows but residuals has length 60")

  # The other direction is just as silent without the check.
  expect_error(moran_i(rnorm(40), co),
               "coords has 50 rows but residuals has length 40")
  expect_error(tulpa_variogram(rnorm(40), co),
               "coords has 50 rows but residuals has length 40")
})

test_that("both spatial diagnostics refuse a degenerate input", {
  skip_on_cran_budget()
  expect_error(tulpa_variogram(rnorm(1), cbind(0, 0)), "at least 2 observations")
  expect_error(moran_i(rnorm(1), cbind(0, 0)), "at least 2 observations")

  # Coincident locations leave no distance axis to bin over.
  co <- cbind(rep(0, 10), rep(0, 10))
  expect_error(tulpa_variogram(rnorm(10), co), "coincident")
})

test_that("tulpa_variogram() bins matched residuals and coordinates", {
  edge <- tulpa_variogram(c(0, 2, 4), cbind(0:2, 0), n_bins = 2, max_dist = 2)
  expect_equal(sum(edge$n_pairs), 3)
  expect_equal(edge$gamma, 4)
  skip_on_cran_budget()
  set.seed(2)
  n  <- 60L
  co <- cbind(runif(n), runif(n))
  vg <- tulpa_variogram(rnorm(n), co, n_bins = 6L)

  expect_s3_class(vg, "tulpa_variogram")
  expect_identical(names(vg), c("dist", "gamma", "n_pairs"))
  expect_true(all(vg$n_pairs > 0L))
  expect_true(all(is.finite(vg$gamma)))
  # Every pair counted at most once: the bins partition [0, max_dist).
  expect_lte(sum(vg$n_pairs), choose(n, 2))

  # The bins hold the pairs they claim: recompute the first by hand.
  d      <- as.numeric(stats::dist(co))
  breaks <- seq(0, max(d) / 2, length.out = 7L)
  expect_identical(vg$n_pairs[1L], sum(d >= breaks[1L] & d < breaks[2L]))
})

test_that("moran_i() returns an htest under both weight schemes", {
  skip_on_cran_budget()
  set.seed(3)
  n  <- 40L
  co <- cbind(runif(n), runif(n))
  r  <- rnorm(n)

  for (w in c("inverse", "knn")) {
    h <- moran_i(r, co, weights = w)
    expect_s3_class(h, "htest")
    expect_true(is.finite(h$statistic[["Moran's I"]]))
    expect_true(h$p.value >= 0 && h$p.value <= 1)
  }
})

skip_on_cran()

test_that("test_outliers() refuses a fit with no extractable response, like its siblings", {
  skip_on_cran()
  set.seed(6)
  d <- data.frame(x = rnorm(80))
  d$y <- rbinom(80, 1, plogis(-0.3 + 0.8 * d$x))
  fit <- tulpa_ep(y ~ x, data = d, family = "binomial")
  # gcol33/tulpa#781 stamps `$y` (and `.internal$fit_args$y`) on every
  # standalone fitter including tulpa_ep(), so a fit with no extractable
  # response no longer occurs naturally here; strip both fields .resolve_obs()
  # reads to exercise its refusal path directly.
  fit$y <- NULL
  fit$.internal$fit_args$y <- NULL
  expect_null(fit$y)

  expect_error(test_outliers(fit), "Cannot extract the observed response from the fit")
  expect_error(test_dispersion(fit), "Cannot extract the observed response from the fit")

  expect_s3_class(test_outliers(fit, observed = d$y, nsim = 20L), "htest")
})

test_that("moran_i() refuses fewer than four observations", {
  co <- cbind(c(0, 1, 2), c(0, 0, 1))
  expect_error(moran_i(c(0.1, -0.3, 0.2), co), "at least 4")
  co4 <- cbind(c(0, 1, 2, 3), c(0, 0, 1, 1))
  expect_true(is.finite(moran_i(c(0.1, -0.3, 0.2, 0.4), co4)$p.value))
})

test_that("the simulation diagnostics read a joint fit's response off its process", {
  skip_if_fast()
  set.seed(11)
  G <- 12L; n <- 120L
  g <- rep(seq_len(G), each = 10L); x <- rnorm(n)
  y <- rpois(n, exp(0.3 + 0.5 * x + rnorm(G, 0, 0.5)[g]))
  blk <- list(list(type = "iid", obs_idx = g, n_units = G))
  arm <- list(y = y, X = cbind(1, x), family = "poisson")
  j1 <- tulpa_nested_laplace_joint(responses = list(y = arm), prior = blk,
                                   control = list(progress = FALSE))
  expect_identical(tulpa:::.resolve_obs(j1, NULL, "test_dispersion()"), y)
  expect_true(is.finite(test_dispersion(j1, nsim = 30L)$p.value))
  j2 <- tulpa_nested_laplace_joint(responses = list(a = arm, b = arm),
                                   prior = blk, control = list(progress = FALSE))
  expect_error(tulpa:::.resolve_obs(j2, NULL, "test_dispersion()"),
               "test_dispersion\\(\\) is not available.*2 arms")
  expect_error(dic(j2), "2 response arms")
})
