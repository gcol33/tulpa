# Mode-centred outer CCD (tulpa_ccd_outer_grid) and tulpa_hyper_grid()'s
# design = "ccd" / extras channel.

.ccd_gauss <- function() {
  # Known outer posterior in u = (log tau, rho) ~ N(mu, S).
  mu <- c(log(5), 0.6)
  S  <- matrix(c(0.25, 0.05, 0.05, 0.02), 2, 2)
  Q  <- solve(S)
  list(mu = mu, S = S, logm = function(theta) {
    d <- c(log(theta[1]), theta[2]) - mu
    as.numeric(-0.5 * t(d) %*% Q %*% d)
  })
}
.ccd_axes <- list(
  list(name = "tau", log_scale = TRUE,  lower = 0.3, upper = 30,   start = 3),
  list(name = "rho", log_scale = FALSE, lower = 0.1, upper = 0.95, start = 0.5))

test_that("a declared atom or slab keeps its measure on a CCD request", {
  inner <- function(h) list(log_marginal = -2 * sum((h - c(1, 0))^2))
  specs <- list(hyper_axis_spec("a", c(0, .5, 1, 2), log_scale = TRUE, atom_mass = .9),
                hyper_axis_spec("b", -2:2))
  run <- function(design) tulpa_hyper_grid(specs, inner, combine = "none",
    design = design, control = list(progress = FALSE))
  fit <- run("ccd")
  expect_match(fit$ccd_declined, "point mass")
  expect_equal(fit$weights, run("grid")$weights)
  expect_gt(sum(fit$weights[fit$theta_grid[, "a"] == 0]), .5)
  expect_equal(fit$theta_median[["a"]], 0)
  specs[[1L]] <- hyper_axis_spec("a", 0:4, slab_bounds = c(1, 3))
  fit <- run("ccd")
  expect_match(fit$ccd_declined, "slab")
  expect_true(all(fit$weights[!fit$theta_grid[, "a"] %in% 1:3] == 0))
})

test_that("CCD mixtures retain draw-aligned log priors and resolved axis spread", {
  shift <- 1e9
  specs <- list(hyper_axis_spec("a", shift + (-3:3)),
                hyper_axis_spec("b", -3:3, log_prior = function(b) -.1 * b^2))
  inner <- function(h) list(log_marginal = -sum((h - c(shift, 0))^2) / 2,
                            beta_mean = h[2L], beta_cov = matrix(1e-18))
  fit <- tulpa_hyper_grid(specs, inner, design = "ccd", seed = 9, n_draws = 60,
                          control = list(progress = FALSE))
  expect_identical(fit$design, "ccd")
  x <- fit$theta_grid[, "a"] - shift
  expect_equal(fit$theta_sd[["a"]], sqrt(sum(fit$weights * (x - sum(fit$weights * x))^2)))
  expect_equal(fit$log_prior, unname(-.1 * fit$theta_grid[, "b"]^2))
  expect_equal(fit$hyper_log_prior_draws, unname(-.1 * fit$draws[, 1L]^2), tolerance = 1e-7)
  expect_null(mcmc_draws(fit))
  fit$draws_kind <- NULL
  expect_null(mcmc_draws(fit))
})

test_that("tulpa_ccd_outer_grid reproduces the Gaussian outer moments", {
  g <- .ccd_gauss()
  set.seed(1)
  cc <- tulpa_ccd_outer_grid(g$logm, .ccd_axes, k_samples = 200L)
  expect_true(cc$ok)
  expect_equal(unname(cc$u_hat), g$mu, tolerance = 1e-3)
  lm <- apply(cc$nodes, 1L, g$logm)
  w  <- cc$dnode * exp(lm - max(lm)); w <- w / sum(w)
  expect_equal(sum(w * log(cc$nodes[, 1])), g$mu[1], tolerance = 1e-2)
  expect_equal(sum(w * cc$nodes[, 2]),      g$mu[2], tolerance = 1e-2)
  # E[tau] = exp(mu1 + S11 / 2) for a log-normal margin.
  expect_equal(sum(w * cc$nodes[, 1]), exp(g$mu[1] + 0.5 * g$S[1, 1]), tolerance = 0.2)
  expect_true(is.finite(cc$pareto_k))
})

test_that("tulpa_ccd_outer_grid declines on a flat or single-axis problem", {
  flat <- tulpa_ccd_outer_grid(function(theta) 0, .ccd_axes, diagnose_k = FALSE)
  expect_false(flat$ok)
  expect_match(flat$reason, "curvature|box|mode")
  one <- tulpa_ccd_outer_grid(function(theta) -(log(theta[1]))^2, .ccd_axes[1],
                              diagnose_k = FALSE)
  expect_false(one$ok)
  expect_match(one$reason, "single axis")
})

test_that("tulpa_hyper_grid integrates on a CCD and pools extras", {
  g <- .ccd_gauss()
  inner <- function(h) {
    th <- c(h[["tau"]], h[["rho"]])
    list(log_marginal = g$logm(th), beta_mean = c(b = th[2]),
         beta_cov = matrix(0.01), extras = list(u = c(log(th[1]), th[2])))
  }
  specs <- list(
    hyper_axis_spec("tau", grid = exp(seq(log(0.3), log(30), length.out = 15)),
                    log_scale = TRUE, bounds = c(0, Inf)),
    hyper_axis_spec("rho", grid = seq(0.1, 0.95, length.out = 15)))
  gr <- tulpa_hyper_grid(specs, inner, n_draws = 0L)
  cc <- tulpa_hyper_grid(specs, inner, n_draws = 0L, design = "ccd",
                         ccd_start = list(tau = 3, rho = 0.5))
  expect_identical(gr$design, "grid")
  expect_identical(cc$design, "ccd")
  expect_null(cc$ccd_declined)
  expect_lt(cc$n_grid, gr$n_grid)
  # Both designs integrate the same posterior: E[log tau], E[rho].
  expect_equal(cc$extras_mean$u, g$mu, tolerance = 2e-2)
  expect_equal(gr$extras_mean$u, g$mu, tolerance = 2e-2)
  expect_equal(unname(cc$beta), g$mu[2], tolerance = 2e-2)
  # The pooled covariance is the law of total covariance over the mixture.
  m <- cc$mixture
  mbar <- sum(m$weights * m$modes[, 1])
  expect_equal(cc$beta_cov[1, 1],
               sum(m$weights * (0.01 + (m$modes[, 1] - mbar)^2)))
  expect_equal(sum(m$weights), 1)
  # A one-dimensional request declines to the grid and says why.
  one <- tulpa_hyper_grid(specs[1], function(h)
    list(log_marginal = -(log(h[["tau"]]) - 1)^2, beta_mean = 0, beta_cov = matrix(1)),
    n_draws = 0L, design = "ccd")
  expect_identical(one$design, "grid")
  expect_match(one$ccd_declined, "single axis")
})
