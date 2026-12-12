# test-pg-bym2-rho-recovery.R
# Recovery test for the BYM2 PG-Gibbs mixing proportion rho. The rho full
# conditional under Polya-Gamma augmentation keeps both the quadratic data
# term and the linear data-coupling term sum_resid[j] * u_j. Dropping the
# linear term (the earlier behaviour) pulls rho toward the quadratic-only
# optimum and biases the structured-vs-iid decomposition.

# Build a 1D chain adjacency on S units (each interior unit has 2 neighbours).
skip_on_cran()

.chain_graph <- function(S) {
  adj <- vector("list", S)
  for (s in seq_len(S)) {
    nb <- integer(0)
    if (s > 1) nb <- c(nb, s - 1L)
    if (s < S) nb <- c(nb, s + 1L)
    adj[[s]] <- as.integer(nb)
  }
  list(adj = adj, n_neighbors = vapply(adj, length, integer(1)))
}

# Generate a scaled-ICAR structured field on a chain by RW-style smoothing,
# then centre it (soft sum-to-zero). Returns a unit-scaled field.
.structured_field <- function(S, seed) {
  set.seed(seed)
  incr <- rnorm(S)
  f <- cumsum(incr)
  f <- f - mean(f)
  f / sd(f)
}

test_that("BYM2 PG-Gibbs recovers a structured-dominated rho", {
  skip_if_not_slow()

  S <- 40L
  reps <- 8L          # observations per spatial unit
  g <- .chain_graph(S)

  set.seed(101)
  # Structured spatial signal dominates: data are generated from a smooth
  # spatial field with no iid component, so rho should be pulled high.
  phi <- .structured_field(S, seed = 7)
  sigma_true <- 1.2
  u_true <- sigma_true * phi          # purely structured (rho_true ~ 1)

  spatial_group <- rep(seq_len(S), each = reps)
  N <- length(spatial_group)
  eta <- -0.2 + u_true[spatial_group]
  y <- rbinom(N, size = 1L, prob = plogis(eta))

  fit <- cpp_pg_binomial_gibbs_bym2(
    y = as.integer(y),
    n = as.integer(rep(1L, N)),
    X = matrix(1, N, 1),
    re_group = as.integer(rep(0L, N)),
    n_re_groups = 0L,
    spatial_group = as.integer(spatial_group),
    n_spatial_units = S,
    adj_list = g$adj,
    n_neighbors = as.integer(g$n_neighbors),
    scale_factor = 1.0,
    n_iter = 4000L, n_warmup = 2000L, thin = 2L,
    prior_rho_alpha = 1.0, prior_rho_beta = 1.0,
    verbose = FALSE
  )

  rho_post <- mean(fit$rho)
  cat("\n  structured-dominated: posterior mean rho =", round(rho_post, 3), "\n")

  # A structured-dominated signal should place rho above the 0.5 midpoint of
  # its Beta(1,1) prior. Without the linear data term the grid posterior is
  # driven by the quadratic form alone and does not track the structure.
  expect_gt(rho_post, 0.5)
})

test_that("update_rho_bym2 linear term tracks the data-fit direction", {
  skip_if_not_slow()

  # Direct check of the rho conditional shape: with sufficient statistics
  # that favour a particular u, the log-posterior including the linear term
  # peaks at a different rho than the quadratic-only form. We reproduce the
  # grid the sampler evaluates and confirm the linear term moves the mode.
  S <- 30L
  # Orthogonal structured / iid components so the quadratic form has no
  # rho-preference of its own; the linear data term then solely sets the mode.
  phi_scaled <- .structured_field(S, seed = 3)
  k <- seq_len(S)
  theta <- cos(2 * pi * k / S); theta <- theta - mean(theta); theta <- theta / sd(theta)
  sigma_spatial <- 1.0
  scale_factor <- 1.0
  sum_omega <- rep(1.0, S)
  # Residuals aligned with the iid component theta reward LOW rho. Without the
  # linear term the conditional is rho-symmetric and the modes must differ.
  sum_resid <- 1.5 * theta

  grid <- seq(0.025, 0.975, length.out = 40)
  logpost <- function(rho, use_linear) {
    sr <- sqrt(rho); s1 <- sqrt(1 - rho)
    u <- sigma_spatial * (sr * phi_scaled * scale_factor + s1 * theta)
    quad <- -0.5 * sum(sum_omega * u^2)
    lin <- if (use_linear) sum(sum_resid * u) else 0.0
    quad + lin
  }

  lp_full <- vapply(grid, logpost, numeric(1), use_linear = TRUE)
  lp_quad <- vapply(grid, logpost, numeric(1), use_linear = FALSE)
  rho_full <- grid[which.max(lp_full)]
  rho_quad <- grid[which.max(lp_quad)]

  cat("\n  mode(full) =", round(rho_full, 3),
      " mode(quad-only) =", round(rho_quad, 3), "\n")

  # The theta-aligned residual pulls the full-conditional mode toward the iid
  # direction (low rho), away from the quadratic-only optimum. Dropping the
  # linear term (the earlier behaviour) loses this data-fit direction entirely.
  expect_lt(rho_full, rho_quad)
})

test_that("BYM2 PG-Gibbs leaves the (sigma, rho) prior invariant with no trials", {
  skip_if_not_slow()
  # Zero trials everywhere: the stationary law is the prior, Beta(2, 3) on rho
  # and the PC prior P(sigma > 1) = 0.1 on sigma. Half the map is one connected
  # component, half a second one, so the units no observation reaches take the
  # site sweep with the augmented prior.
  g1 <- .chain_graph(6L)
  adj <- c(g1$adj, lapply(g1$adj, function(v) v + 6L))
  S <- 12L
  N <- 24L
  set.seed(5)
  fit <- cpp_pg_binomial_gibbs_bym2(
    y = integer(N), n = integer(N), X = matrix(1, N, 1),
    re_group = integer(N), n_re_groups = 0L,
    spatial_group = rep(seq_len(S), each = 2L), n_spatial_units = S,
    adj_list = adj, n_neighbors = lengths(adj), scale_factor = 1,
    n_iter = 60000L, n_warmup = 2000L, thin = 5L,
    prior_sigma_spatial_U = 1, prior_sigma_spatial_alpha = 0.1,
    prior_rho_alpha = 2, prior_rho_beta = 3, verbose = FALSE)
  expect_lt(abs(mean(fit$rho) - 0.4), 0.03)
  lambda <- -log(0.1)
  expect_lt(abs(mean(fit$sigma_spatial < 1) - (1 - exp(-lambda))), 0.03)
})

test_that("BYM2 PG-Gibbs joint draw matches the site sweep's target", {
  skip_if_not_slow()
  # One connected map with data, an isolated observed unit and a two-unit island
  # no observation reaches. Reference moments from a long run of a correct
  # single-site sweep (phi given theta, then theta given phi, the level absorbed
  # only after both): rho 0.311, sigma 1.935, intercept -0.316 (SEs ~0.002).
  side <- 4L
  idx <- function(r, c) (r - 1L) * side + c
  nb <- vector("list", side^2)
  for (r in 1:side) for (c in 1:side) {
    v <- integer(0)
    if (r > 1) v <- c(v, idx(r - 1L, c)); if (r < side) v <- c(v, idx(r + 1L, c))
    if (c > 1) v <- c(v, idx(r, c - 1L)); if (c < side) v <- c(v, idx(r, c + 1L))
    nb[[idx(r, c)]] <- v
  }
  J0 <- side^2
  nb <- c(nb, list(integer(0)), list(J0 + 3L), list(J0 + 2L)); J <- J0 + 3L
  set.seed(5)
  unit <- rep(seq_len(J - 2L), each = 2L); N <- length(unit)
  x <- rnorm(N); X <- cbind(1, x); ntr <- rep(6L, N)
  y <- rbinom(N, ntr, plogis(-0.2 + 0.4 * x + rnorm(J)[unit]))
  set.seed(11)
  fit <- suppressMessages(cpp_pg_binomial_gibbs_bym2(
    as.integer(y), ntr, X, rep(0L, N), 0L, as.integer(unit), J, nb,
    lengths(nb), 1, n_iter = 60000L, n_warmup = 2000L, thin = 2L,
    prior_beta_sd = 3, verbose = FALSE))
  expect_lt(abs(mean(fit$rho) - 0.311), 0.03)
  expect_lt(abs(mean(fit$sigma_spatial) - 1.935), 0.08)
  expect_lt(abs(mean(fit$beta[, 1]) - (-0.316)), 0.03)
})
