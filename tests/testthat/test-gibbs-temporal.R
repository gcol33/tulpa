
skip_on_cran_budget()

test_that("dispatch_gibbs_temporal rejects rw2, non-binomial, and spatial+temporal", {
  skip_on_cran_budget()
  spec_rw2 <- validate_temporal_multiscale(
    temporal_multiscale("t", trend = "rw2"),
    data = data.frame(t = rep(1:5, 2))
  )
  n <- 10L
  expect_error(
    tulpa_gibbs(y = rbinom(n, 5L, 0.5), n_trials = rep(5L, n),
                X = cbind(1, rnorm(n)), group = rep(1L, n), n_groups = 0L,
                family = "binomial", temporal = spec_rw2,
                control = list(n_iter = 50L, warmup = 25L)),
    "rw2"
  )

  spec_rw1 <- validate_temporal_multiscale(
    temporal_multiscale("t", trend = "rw1"),
    data = data.frame(t = rep(1:5, 2))
  )
  expect_error(
    tulpa_gibbs(y = rpois(n, 2), n_trials = rep(1L, n),
                X = cbind(1, rnorm(n)), group = rep(1L, n), n_groups = 0L,
                family = "poisson", temporal = spec_rw1,
                control = list(n_iter = 50L, warmup = 25L)),
    "binomial"
  )

  W <- rook_adj(2L, 5L)
  expect_error(
    tulpa_gibbs(y = rbinom(n, 5L, 0.5), n_trials = rep(5L, n),
                X = cbind(1, rnorm(n)), group = rep(1L, n), n_groups = 0L,
                family = "binomial",
                spatial = list(type = "icar", adjacency = W,
                               spatial_idx = seq_len(n)),
                temporal = spec_rw1,
                control = list(n_iter = 50L, warmup = 25L)),
    "Combined spatial \\+ temporal"
  )
})

skip_on_cran()
# Wiring + recovery for the multiscale temporal Polya-Gamma Gibbs sampler reached
# through tulpa_gibbs(temporal = ...) -> dispatch_gibbs_temporal(). Increment 5
# of the gibbs-spatial front-door work (dev_notes/plan_gibbs_spatial_frontdoor.md).

test_that("tulpa_gibbs(temporal = rw1 trend) recovers the slope on simulated data", {
  skip_if_not_slow()
  set.seed(7)
  Tt   <- 40L
  reps <- 8L
  time <- rep(seq_len(Tt), each = reps)          # 1-based per-obs time index
  N    <- length(time)

  # RW1 trend. The kernel centres it each sweep and absorbs the removed level
  # into the intercept, so eta is unchanged and both are identified.
  trend_true <- cumsum(rnorm(Tt, 0, 0.30))
  trend_true <- trend_true - mean(trend_true)

  beta_true <- c(0.1, -0.5)
  x   <- rnorm(N)                                # varies within each time block
  X   <- cbind(1, x)
  eta <- as.numeric(X %*% beta_true) + trend_true[time]
  ntr <- rep(6L, N)
  y   <- rbinom(N, ntr, plogis(eta))

  spec <- validate_temporal_multiscale(
    temporal_multiscale("t", trend = "rw1", short_term = "none"),
    data = data.frame(t = time)
  )
  fit <- tulpa_gibbs(
    y = y, n_trials = ntr, X = X, group = rep(1L, N), n_groups = 0L,
    family = "binomial", temporal = spec,
    control = list(n_iter = 3000L, warmup = 1500L)
  )

  expect_equal(ncol(draws_block(fit, "trend")), Tt)
  expect_true(all(is.finite(draws_block(fit, "log_sigma2_trend"))))
  # short_term = "none" and no seasonal period: those components carry no
  # columns, and no AR1 correlation is reported.
  expect_equal(ncol(draws_block(fit, "short_term")), 0L)
  expect_false(any(c("log_sigma2_short", "log_sigma2_seasonal",
                     "logit_rho_short") %in% colnames(fit$draws)))

  # Every stored draw is centred exactly, not on average: the level is removed
  # inside the sweep rather than being left for the summary to subtract.
  expect_lt(max(abs(rowMeans(draws_block(fit, "trend")))), 1e-8)

  # Both fixed effects recover. The intercept is the one the un-centred kernel
  # could not identify: discarding the removed mean each sweep let the field
  # level wander against it, so only the slope was assertable.
  beta_hat <- colMeans(fixed_draws(fit))
  expect_lt(abs(beta_hat[2] - beta_true[2]), 0.25)
  expect_lt(abs(beta_hat[1] - beta_true[1]), 0.2)
})

test_that("the temporal kernel refuses components with no increments", {
  skip_on_cran_budget()
  run <- function(time_idx, n_times, period, trend) {
    cpp_pg_binomial_gibbs_temporal(
      y = c(1L, 0L, 1L, 0L, 1L, 1L), n = rep(1L, 6), X = matrix(1, 6, 1),
      re_group = rep(1L, 6), n_re_groups = 0L, time_idx = time_idx,
      n_times = n_times, seasonal_period = period, trend_type = trend,
      short_type = 0L, n_iter = 20L, n_warmup = 10L, verbose = FALSE)
  }
  expect_error(run(rep(1:3, 2), 3L, 1L, 0L), "seasonal_period")
  expect_error(run(rep(1L, 6), 1L, 0L, 1L), "at least 2 time points")
  expect_no_error(run(rep(1:3, 2), 3L, 2L, 1L))
})
