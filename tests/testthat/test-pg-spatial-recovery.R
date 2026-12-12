# Parameter-recovery tests for the binomial Polya-Gamma spatial/temporal Gibbs
# kernels (gcol33/tulpa#143). These kernels are exported but not yet wired to a
# front door; the tests fit them directly on simulated data with a known field
# and assert recovery, so the fixes are validated rather than assumed.

skip_on_cran()

chain_adj <- function(n_s) {
  nb <- lapply(seq_len(n_s), function(i) setdiff(c(i - 1L, i + 1L), c(0L, n_s + 1L)))
  list(adj_list = nb, n_neighbors = vapply(nb, length, integer(1)))
}

test_that("NNGP Gibbs refuses duplicate locations and non-preceding parents", {
  coords <- cbind(1:3, 3:1)
  ni <- compute_nngp_neighbors(coords, 1)
  run <- function(order, idx = ni$nn_idx) cpp_pg_binomial_gibbs_gp(
    0:2, rep(2L, 3), matrix(1, 3), integer(3), 0L, coords,
    idx, ni$nn_dist, order, 3L, 1L, 1, 1, 0L, 1, 0.5, 2, n_iter = 2L,
    n_warmup = 1L)
  expect_error(run(c(0L, 0L, 2L)), "permutation")
  ni$nn_idx[2, 1] <- 2L
  expect_error(run(0:2), "preceding")
})

test_that("binomial ICAR Gibbs recovers intercept, field, and tau", {
  skip_on_cran()
  set.seed(11)
  n_s <- 30L; reps <- 20L; ntr <- 30L; b0 <- -0.4
  adj <- chain_adj(n_s)
  f <- cumsum(rnorm(n_s, 0, 0.35)); f <- f - mean(f)   # RW1-like ICAR field
  unit <- rep(seq_len(n_s), each = reps)
  y <- rbinom(length(unit), ntr, plogis(b0 + f[unit]))
  X <- matrix(1, length(unit), 1)

  fit <- cpp_pg_binomial_gibbs_spatial(
    y = as.integer(y), n = rep(ntr, length(y)), X = X,
    re_group = rep(0L, length(y)), n_re_groups = 0L,
    spatial_group = as.integer(unit), n_spatial_units = n_s,
    adj_list = adj$adj_list, n_neighbors = adj$n_neighbors,
    n_iter = 3000L, n_warmup = 1500L, thin = 1L, verbose = FALSE)

  b0_hat <- mean(fit$beta[, 1])
  f_hat  <- colMeans(fit$spatial)
  # Intercept recovered (the mean-absorbing centering keeps eta invariant), the
  # field tracks truth, and it is sum-to-zero. tau is well-identified at n = 30
  # trials (weakly identified, so railing, only under Bernoulli data).
  expect_lt(abs(b0_hat - b0), 0.15)
  expect_gt(stats::cor(f_hat, f), 0.9)
  expect_lt(abs(mean(f_hat)), 1e-6)
  expect_gt(mean(fit$tau), 3)      # not railed to the tiny-field degenerate mode
  expect_lt(mean(fit$tau), 60)
})

test_that("binomial NNGP GP Gibbs recovers intercept, field, and sigma2", {
  skip_on_cran()
  set.seed(7)
  N <- 80L; ntr <- 40L; b0 <- 0.3
  sigma2_true <- 1.0; phi_true <- 0.20
  coords <- cbind(runif(N), runif(N))
  K <- sigma2_true * exp(-as.matrix(dist(coords)) / phi_true)
  f <- as.numeric(t(chol(K + 1e-8 * diag(N))) %*% rnorm(N))
  y <- rbinom(N, ntr, plogis(b0 + f))
  X <- matrix(1, N, 1)
  nn <- 10L
  ni <- compute_nngp_neighbors(coords, nn)

  fit <- cpp_pg_binomial_gibbs_gp(
    y = as.integer(y), n = rep(ntr, N), X = X,
    re_group = rep(0L, N), n_re_groups = 0L, coords = coords,
    nn_idx = ni$nn_idx, nn_dist = ni$nn_dist,
    nn_order = as.integer((ni$nn_order %||% seq_len(N)) - 1L),
    n_spatial = N, nn = nn,
    sigma2_gp_init = 0.5, phi_gp_init = 0.5, cov_type = 0L,
    prior_phi_U = 0.05, prior_phi_alpha = 0.5, prior_range_dim = 2,
    n_iter = 2500L, n_warmup = 1250L, thin = 1L, verbose = FALSE)

  # Before the fix the kernel diverged (sigma2 railed as w was treated iid, phi
  # did a data-free random walk, and the unanchored field level blew the
  # intercept up past 10). It now recovers the intercept, the field, and the
  # variance. The range phi is weakly identified from data, so it is not asserted.
  expect_lt(abs(mean(fit$beta[, 1]) - b0), 0.5)
  expect_gt(stats::cor(colMeans(fit$gp), f), 0.8)
  # The field is proper, so its level is drawn with the intercept rather than
  # removed into it (gcol33/tulpa#761): the level moves, and what the data
  # identify is the sum.
  expect_gt(stats::sd(rowMeans(fit$gp)), 0.05)
  expect_lt(abs(mean(fit$beta[, 1] + rowMeans(fit$gp)) - (b0 + mean(f))), 0.25)
  expect_gt(mean(fit$sigma2_gp), 0.3)               # not railed
  expect_lt(mean(fit$sigma2_gp), 6)
})

test_that("binomial multiscale NNGP GP Gibbs recovers the total field", {
  skip_on_cran()
  set.seed(9)
  N <- 80L; ntr <- 40L; b0 <- 0.2
  coords <- cbind(runif(N), runif(N))
  K <- exp(-as.matrix(dist(coords)) / 0.25)
  f <- as.numeric(t(chol(K + 1e-8 * diag(N))) %*% rnorm(N)); f <- f - mean(f)
  y <- rbinom(N, ntr, plogis(b0 + f)); X <- matrix(1, N, 1)
  nl <- 8L; nr <- 12L
  il <- compute_nngp_neighbors(coords, nl); ir <- compute_nngp_neighbors(coords, nr)

  fit <- cpp_pg_binomial_gibbs_multiscale_gp(
    y = as.integer(y), n = rep(ntr, N), X = X,
    re_group = rep(0L, N), n_re_groups = 0L, coords = coords,
    nn_idx_local = il$nn_idx, nn_dist_local = il$nn_dist,
    nn_order_local = as.integer(il$nn_order - 1L), nn_local = nl,
    nn_idx_regional = ir$nn_idx, nn_dist_regional = ir$nn_dist,
    nn_order_regional = as.integer(ir$nn_order - 1L), nn_regional = nr,
    n_spatial = N, sigma2_local_init = 0.5, phi_local_init = 0.15,
    sigma2_regional_init = 0.5, phi_regional_init = 0.6, cov_type = 0L,
    prior_sigma_local_U = 2, prior_sigma_local_alpha = 0.05,
    prior_phi_local_U = 0.05, prior_phi_local_alpha = 0.05,
    prior_sigma_regional_U = 2, prior_sigma_regional_alpha = 0.05,
    prior_phi_regional_U = 0.25, prior_phi_regional_alpha = 0.05,
    prior_range_dim = 2,
    n_iter = 2000L, n_warmup = 1000L, thin = 1L, verbose = FALSE)

  # The local + regional split is only weakly identified, but their sum (the
  # total field) recovers and the intercept no longer diverges. Total variance
  # (sigma2_local + sigma2_regional) is near the truth (1.0).
  ftot <- colMeans(fit$w_local) + colMeans(fit$w_regional)
  expect_lt(abs(mean(fit$beta[, 1]) - b0), 0.5)
  expect_gt(stats::cor(ftot, f), 0.8)
  expect_gt(mean(fit$sigma2_local) + mean(fit$sigma2_regional), 0.4)
  expect_lt(mean(fit$sigma2_local) + mean(fit$sigma2_regional), 3)
})

test_that("binomial temporal AR1 Gibbs recovers the field and samples rho", {
  skip_on_cran()
  set.seed(4)
  Tt <- 40L; reps <- 25L; ntr <- 20L; b0 <- 0.1; rho_true <- 0.7
  f <- as.numeric(arima.sim(list(ar = rho_true), Tt, sd = 0.5)); f <- f - mean(f)
  tm <- rep(seq_len(Tt), each = reps)
  y <- rbinom(length(tm), ntr, plogis(b0 + f[tm]))
  X <- matrix(1, length(tm), 1)

  fit <- cpp_pg_binomial_gibbs_temporal(
    y = as.integer(y), n = rep(ntr, length(tm)), X = X,
    re_group = rep(0L, length(tm)), n_re_groups = 0L,
    time_idx = as.integer(tm), n_times = Tt,
    seasonal_period = 0L, trend_type = 0L, short_type = 1L, rho_short_init = 0.5,
    n_iter = 3000L, n_warmup = 1500L, thin = 1L, verbose = FALSE)

  # Field recovers, and rho_short is now sampled (was fixed at its init and
  # reported as a posterior) via the correct both-neighbour AR1 conditional.
  expect_gt(stats::cor(colMeans(fit$short_term), f), 0.9)
  expect_gt(stats::sd(fit$rho_short), 0.01)          # rho is sampled, not stuck
  expect_lt(abs(mean(fit$rho_short) - rho_true), 0.25)
})

test_that("binomial BYM2 Gibbs recovers the total field, intercept, and sigma", {
  skip_on_cran()
  set.seed(3)
  n_s <- 30L; reps <- 20L; ntr <- 30L; b0 <- -0.2
  adj <- chain_adj(n_s)
  phi_s <- cumsum(rnorm(n_s, 0, 0.4)); phi_s <- phi_s - mean(phi_s)
  theta <- rnorm(n_s, 0, 0.5)
  b_field <- (phi_s + theta); b_field <- b_field - mean(b_field)
  unit <- rep(seq_len(n_s), each = reps)
  y <- rbinom(length(unit), ntr, plogis(b0 + b_field[unit]))
  X <- matrix(1, length(unit), 1)

  fit <- cpp_pg_binomial_gibbs_bym2(
    y = as.integer(y), n = rep(ntr, length(y)), X = X,
    re_group = rep(0L, length(y)), n_re_groups = 0L,
    spatial_group = as.integer(unit), n_spatial_units = n_s,
    adj_list = adj$adj_list, n_neighbors = adj$n_neighbors, scale_factor = 1.0,
    n_iter = 3000L, n_warmup = 1500L, thin = 1L, verbose = FALSE)

  # The total field, intercept, and total SD recover after the conditional-mean
  # fix (each component's update now removes only the OTHER component's
  # contribution). The mixing rho (structured vs unstructured split) is
  # inherently weakly identified in BYM2, so it is not asserted.
  expect_gt(stats::cor(colMeans(fit$spatial), b_field), 0.9)
  expect_lt(abs(mean(fit$beta[, 1]) - b0), 0.3)
  expect_gt(mean(fit$sigma_spatial), 0.6)
  expect_lt(mean(fit$sigma_spatial), 1.8)
})

test_that("binomial RSR Gibbs recovers the projected field, intercept, and tau", {
  skip_on_cran()
  set.seed(5)
  n_s <- 30L; reps <- 20L; ntr <- 30L; b0 <- 0.15
  adj <- chain_adj(n_s)
  f <- cumsum(rnorm(n_s, 0, 0.35)); f <- f - mean(f)
  unit <- rep(seq_len(n_s), each = reps)
  y <- rbinom(length(unit), ntr, plogis(b0 + f[unit]))
  X <- matrix(1, length(unit), 1)
  P <- diag(n_s) - matrix(1 / n_s, n_s, n_s)   # P_perp: project out the intercept

  fit <- cpp_pg_binomial_gibbs_rsr(
    y = as.integer(y), n = rep(ntr, length(y)), X = X,
    re_group = rep(0L, length(y)), n_re_groups = 0L,
    spatial_group = as.integer(unit), n_spatial_units = n_s,
    adj_list = adj$adj_list, n_neighbors = adj$n_neighbors,
    rsr_projection = as.numeric(t(P)), rsr_n = n_s,
    n_iter = 3000L, n_warmup = 1500L, thin = 1L, verbose = FALSE)

  # Reuses the fixed ICAR field + tau (component-aware) updates; the projected
  # field, intercept, and tau recover.
  expect_gt(stats::cor(colMeans(fit$spatial), f), 0.9)
  expect_lt(abs(mean(fit$beta[, 1]) - b0), 0.2)
  expect_gt(mean(fit$tau), 3)
  expect_lt(mean(fit$tau), 40)
})

test_that("NNGP Gibbs leaves the PC range prior invariant when no trial informs it", {
  skip_if_not_slow()
  set.seed(3)
  N <- 15L
  coords <- cbind(runif(N), runif(N))
  ni <- compute_nngp_neighbors(coords, 4L)
  # Zero trials: the likelihood is flat, so the chain's stationary law for the
  # range is its prior, P(phi < 0.3) = 0.3 in two dimensions.
  res <- cpp_pg_binomial_gibbs_gp(
    y = integer(N), n = integer(N), X = matrix(1, N, 1), re_group = integer(N),
    n_re_groups = 0L, coords = coords, nn_idx = ni$nn_idx,
    nn_dist = ni$nn_dist, nn_order = as.integer(ni$nn_order - 1L),
    n_spatial = N, nn = 4L, sigma2_gp_init = 1, phi_gp_init = 0.3,
    cov_type = 0L, prior_phi_U = 0.3, prior_phi_alpha = 0.3,
    prior_range_dim = 2, n_iter = 400000L, n_warmup = 5000L, thin = 50L,
    verbose = FALSE)
  p <- c(0.25, 0.5, 0.75)
  q <- tulpa:::.pc_range_quantile(p, 0.3, 0.3, 2)
  expect_lt(max(abs(vapply(q, function(v) mean(res$phi_gp < v), 0) - p)), 0.06)
})
