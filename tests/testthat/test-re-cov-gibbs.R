# Exact-target Gibbs estimation of a random-effect covariance Sigma
# (Bias-1 fix: sample the joint posterior p(beta, b, Sigma | y) so the
# variance components are not shrunk by the Laplace/PQL approximation of the
# non-Gaussian random-effect conditional).

sim_corr_gibbs <- function(seed, G = 50L, npg = 15L, beta = c(-0.3, 0.7),
                           Sigma = matrix(c(0.8^2, 0.5 * 0.8 * 0.6,
                                            0.5 * 0.8 * 0.6, 0.6^2), 2)) {
  set.seed(seed)
  N <- G * npg
  grp <- rep(seq_len(G), each = npg)
  x <- rnorm(N)
  X <- cbind(1, x)
  Z <- cbind(1, x)
  u <- t(t(chol(Sigma)) %*% matrix(rnorm(2 * G), nrow = 2))
  eta <- as.numeric(X %*% beta) + rowSums(Z * u[grp, ])
  y <- rbinom(N, 1L, plogis(eta))
  list(y = y, X = X, Z = Z, grp = grp, G = G, N = N, Sigma = Sigma)
}

# A fixed-effect-only model has no covariance block for the sweep to update:
# tulpa_re_cov_gibbs() used to build an empty `layout` and reach the C++ sweep
# with it, failing with the internal message "`blocks` must hold at least one
# block" instead of the plain refusal tulpa_re_cov_nested() already gives
# (gcol33/tulpa#771). Fast (no pilot solve reached), so no skip_if_not_slow().
test_that("tulpa_re_cov_gibbs() refuses a model with no random-effect term", {
  set.seed(13); n <- 60
  d <- data.frame(x = rnorm(n)); d$y <- rbinom(n, 1, plogis(0.2 + 0.5 * d$x))
  expect_error(
    tulpa_re_cov_gibbs(d$y, rep(1L, n), cbind(1, d$x), list(),
                       family = "binomial"),
    "no random-effect terms")
  expect_error(
    tulpa(y ~ x, data = d, family = "binomial", mode = "re_cov_gibbs"),
    "no random-effect terms")
})

test_that("tulpa_re_cov_gibbs() checks the inverse-Wishart prior before sampling", {
  # The conjugate draw factors prior_scale + sum_g b b' and draws chi-squares
  # on prior_df + G - i, so an indefinite scale or a df that is not a number
  # has nothing to draw from; both are refused before the pilot solve.
  set.seed(1); G <- 6L; n <- 4L * G
  grp <- rep(seq_len(G), each = 4L); x <- rnorm(n); y <- rbinom(n, 1, 0.5)
  full <- list(idx = grp, n_groups = G, n_coefs = 2L, Z = cbind(1, x))
  diag_t <- list(idx = grp, n_groups = G, n_coefs = 2L, Z = cbind(1, x),
                 correlated = FALSE)
  fit_with <- function(term, ...) tulpa_re_cov_gibbs(
    y, NULL, cbind(1, x), term, family = "binomial",
    control = list(n_iter = 10L, warmup = 10L), ...)
  expect_error(fit_with(full, prior_scale = matrix(c(1, 2, 2, 1), 2)),
               "positive-definite")
  expect_error(fit_with(diag_t, prior_scale = diag(c(-5, 1))), "positive-definite")
  expect_error(fit_with(full, prior_scale = matrix(c(1, 0.2, 0, 1), 2)),
               "symmetric")
  expect_error(fit_with(full, prior_df = NA), "`prior_df` must be NULL or a single")
  expect_error(fit_with(full, prior_df = c(3, 4)), "`prior_df` must be NULL or a single")
})

skip_on_cran_budget()

# gcol33/tulpa#875: where a block's design column repeats a fixed-effect column,
# beta_j + d, b_{g,c} - d leaves eta unchanged, and the one-block random walks
# crossed that ridge at the narrow conditional step: intercept bulk-ESS 1 to 11
# of 2000 on a gaussian (1 + x | g), estimates 0.42 to 0.92 across seeds
# against lmer's 0.82. The sweep now draws the translation exactly.
test_that("the fixed-effect alias of each RE design column is found exactly", {
  skip_on_cran_budget()
  X <- cbind(1, x = c(0.5, -1, 2, 0.3), z = c(1, 1, 2, 2))
  expect_identical(.re_gibbs_fixed_alias(cbind(1, X[, "x"]), X), c(0L, 1L))
  # a slope with no matching fixed column, and an intercept-free term
  expect_identical(.re_gibbs_fixed_alias(cbind(c(3, 1, 4, 1)), X), -1L)
  expect_identical(.re_gibbs_fixed_alias(cbind(X[, "z"]), X), 2L)
  # correlated with a fixed column is not a repeat of it
  expect_identical(.re_gibbs_fixed_alias(cbind(X[, "x"] + 1e-3), X), -1L)
})

test_that("a flat fixed-effect prior (sd = Inf) lets the beta moves run", {
  skip_on_cran_budget()
  # Read as a normal density, sd = Inf is -Inf at every beta, so the random
  # walk and the Newton move compared -Inf with -Inf and refused every
  # proposal: the slope stayed at its pilot value through the whole chain.
  # A flat prior and a very wide proper one describe the same posterior.
  set.seed(1)
  G <- 15L; per <- 8L; n <- G * per
  grp <- rep(seq_len(G), each = per); x <- rnorm(n)
  y <- rbinom(n, 1, plogis(-0.3 + 0.8 * x + rnorm(G, 0, 0.7)[grp]))
  term <- list(idx = grp, n_groups = G, n_coefs = 1L)
  run <- function(sd) tulpa_re_cov_gibbs(
    y, NULL, cbind(1, x), term, family = "binomial",
    beta_prior = list(mean = 0, sd = sd),
    control = list(n_iter = 1500L, warmup = 500L, seed = 2))
  flat <- run(Inf)
  wide <- run(1e4)
  expect_gt(flat$accept$beta, 0.1)
  expect_gt(flat$accept$beta_newton, 0.1)
  sd_flat <- apply(flat$beta_draws, 2, sd)
  sd_wide <- apply(wide$beta_draws, 2, sd)
  expect_true(all(sd_flat > 0.5 * sd_wide & sd_flat < 2 * sd_wide))
  expect_true(all(abs(colMeans(flat$beta_draws) - colMeans(wide$beta_draws)) <
                    0.5 * sd_wide))
  expect_true(all(is.finite(flat$log_prob)))
})

skip_on_cran()


test_that("the sweep's inverse-Wishart draw reproduces the inverse-Wishart mean", {
  skip_if_not_slow()
  set.seed(1L)
  nu <- 20L; p <- 2L
  Lambda <- matrix(c(2, 0.5, 0.5, 1), 2)
  draws <- replicate(8000L, tulpa:::cpp_test_rinvwishart(nu, Lambda), simplify = FALSE)
  Sbar <- Reduce(`+`, draws) / length(draws)
  # E[Sigma] = Lambda / (nu - p - 1)
  expect_equal(Sbar, Lambda / (nu - p - 1L), tolerance = 0.05)
  # every draw is SPD
  expect_true(all(vapply(draws[1:200],
    function(S) min(eigen(S, symmetric = TRUE, only.values = TRUE)$values) > 0,
    logical(1))))
})


test_that("tulpa_re_cov_gibbs returns a well-formed posterior", {
  skip_if_not_slow()
  d <- sim_corr_gibbs(1L)
  re_term <- list(idx = d$grp, n_groups = d$G, n_coefs = 2L, Z = d$Z)
  res <- tulpa_re_cov_gibbs(d$y, rep(1L, d$N), d$X, re_term,
                            family = "binomial",
                            control = list(n_iter = 1500L, warmup = 800L, seed = 11L))

  expect_equal(res$n_kept, 1500L)
  expect_length(res$Sigma_draws, 1500L)
  expect_equal(dim(res$beta_draws), c(1500L, 2L))

  expect_setequal(res$posterior$parameter,
                  c("sigma_1", "sigma_2", "rho_12",
                    "Sigma_11", "Sigma_12", "Sigma_22"))
  expect_true(all(res$posterior$ci_lo <= res$posterior$median + 1e-8))
  expect_true(all(res$posterior$median <= res$posterior$ci_hi + 1e-8))

  # Sigma_mean SPD; rho in range
  expect_equal(res$Sigma_mean, t(res$Sigma_mean), tolerance = 1e-10)
  expect_true(all(eigen(res$Sigma_mean, symmetric = TRUE,
                        only.values = TRUE)$values > 0))
  rho <- res$posterior[res$posterior$parameter == "rho_12", ]
  expect_gte(rho$ci_lo, -1)
  expect_lte(rho$ci_hi, 1)

  # adapted acceptance rates land in a sane Metropolis window
  expect_gt(res$accept$beta, 0.05)
  expect_lt(res$accept$beta, 0.95)
  expect_gt(res$accept$b, 0.05)
  expect_lt(res$accept$b, 0.95)
})


test_that("Gibbs debias recovers Sigma with covering intervals", {
  skip_if_not_slow()
  truth <- c(sigma_1 = 0.8, sigma_2 = 0.6, rho_12 = 0.5)
  covered <- c(sigma_1 = 0L, sigma_2 = 0L, rho_12 = 0L)
  med <- matrix(NA_real_, 4L, 3L, dimnames = list(NULL, names(truth)))
  for (s in seq_len(4L)) {
    d <- sim_corr_gibbs(200L + s)
    re_term <- list(idx = d$grp, n_groups = d$G, n_coefs = 2L, Z = d$Z)
    res <- tulpa_re_cov_gibbs(d$y, rep(1L, d$N), d$X, re_term,
                              family = "binomial",
                              control = list(n_iter = 1500L, warmup = 800L,
                                             seed = 500L + s))
    for (nm in names(truth)) {
      row <- res$posterior[res$posterior$parameter == nm, ]
      med[s, nm] <- row$median
      if (truth[[nm]] >= row$ci_lo && truth[[nm]] <= row$ci_hi)
        covered[[nm]] <- covered[[nm]] + 1L
    }
  }
  # 95% intervals cover truth in the large majority of the 4 seeds
  expect_gte(covered[["sigma_1"]], 3L)
  expect_gte(covered[["sigma_2"]], 3L)
  expect_gte(covered[["rho_12"]], 2L)

  # Point recovery: the posterior-median scales sit near truth (no gross
  # downward shrink). Averaged over seeds, within ~25% of the true scales.
  expect_lt(abs(mean(med[, "sigma_1"]) - 0.8) / 0.8, 0.25)
  expect_lt(abs(mean(med[, "sigma_2"]) - 0.6) / 0.6, 0.25)
})


test_that("Gibbs samples a diagonal (uncorrelated) block exactly", {
  skip_if_not_slow()
  set.seed(31L)
  G <- 60L; npg <- 15L; N <- G * npg
  grp <- rep(seq_len(G), each = npg)
  x <- rnorm(N); X <- cbind(1, x); Z <- cbind(1, x)
  u <- cbind(rnorm(G, 0, 0.8), rnorm(G, 0, 0.5))   # independent
  eta <- as.numeric(X %*% c(-0.3, 0.6)) + rowSums(Z * u[grp, ])
  y <- rbinom(N, 1L, plogis(eta))

  rt <- list(idx = grp, n_groups = G, n_coefs = 2L, Z = Z, correlated = FALSE)
  res <- tulpa_re_cov_gibbs(y, rep(1L, N), X, rt, family = "binomial",
                            control = list(n_iter = 1500L, warmup = 800L, seed = 12L))

  # diagonal: no correlation parameter; off-diagonal Sigma identically zero
  expect_setequal(res$posterior$parameter,
                  c("sigma_1", "sigma_2", "Sigma_11", "Sigma_22"))
  expect_equal(res$Sigma_mean[1L, 2L], 0)
  expect_true(all(vapply(res$Sigma_draws, function(S) S[1L, 2L] == 0, logical(1))))
  # scales recovered to the right ballpark
  s1 <- res$posterior[res$posterior$parameter == "sigma_1", ]
  s2 <- res$posterior[res$posterior$parameter == "sigma_2", ]
  expect_lt(abs(s1$median - 0.8) / 0.8, 0.30)
  expect_lt(abs(s2$median - 0.5) / 0.5, 0.35)
})


test_that("Gibbs samples several terms jointly", {
  skip_if_not_slow()
  set.seed(41L)
  G <- 40L; H <- 25L; npg <- 14L; N <- G * npg
  g <- rep(seq_len(G), each = npg)
  h <- sample.int(H, N, replace = TRUE)
  x <- rnorm(N); X <- cbind(1, x); Zg <- cbind(1, x)
  Sg <- matrix(c(0.8^2, 0.4 * 0.8 * 0.5, 0.4 * 0.8 * 0.5, 0.5^2), 2)
  ug <- t(t(chol(Sg)) %*% matrix(rnorm(2 * G), 2))
  uh <- rnorm(H, 0, 0.6)
  eta <- as.numeric(X %*% c(-0.2, 0.6)) + rowSums(Zg * ug[g, ]) + uh[h]
  y <- rbinom(N, 1L, plogis(eta))

  re_terms <- list(
    list(idx = g, n_groups = G, n_coefs = 2L, Z = Zg, correlated = TRUE,
         label = "g"),
    list(idx = h, n_groups = H, n_coefs = 1L, correlated = FALSE, label = "h")
  )
  res <- tulpa_re_cov_gibbs(y, rep(1L, N), X, re_terms, family = "binomial",
                            control = list(n_iter = 1000L, warmup = 600L, seed = 13L))

  expect_equal(res$n_blocks, 2L)
  expect_setequal(res$posterior$parameter,
                  c("g.sigma_1", "g.sigma_2", "g.rho_12",
                    "g.Sigma_11", "g.Sigma_12", "g.Sigma_22",
                    "h.sigma_1", "h.Sigma_11"))
  # each recorded sweep carries a per-block list of Sigma matrices
  expect_length(res$Sigma_draws[[1L]], 2L)
  expect_named(res$Sigma_mean, c("g", "h"))
  # both grouping scales positive, h variance recovered to ballpark
  expect_gt(res$posterior[res$posterior$parameter == "h.sigma_1", "median"], 0)
  hrow <- res$posterior[res$posterior$parameter == "h.sigma_1", ]
  expect_lt(abs(hrow$median - 0.6) / 0.6, 0.45)
})


# gcol33/tulpa#216: the debias must be shown as a DIFFERENTIAL, not asserted in
# the abstract. On small binary groups (many groups, few 0/1 obs each) the
# Laplace/nested body under-disperses the RE SD; the exact-conjugate Gibbs draw
# of Sigma lifts it back toward truth. This fits the SAME data both ways and
# asserts Gibbs sits above the nested estimate and closer to the true sigma.
test_that("Gibbs lifts the under-dispersed nested sigma toward truth (small binary)", {
  skip_on_cran()
  skip_if_not_slow()
  sigma_true <- 1.0
  sim <- function(seed, G = 80L, npg = 3L) {
    set.seed(seed); N <- G * npg; grp <- rep(seq_len(G), each = npg)
    u <- rnorm(G, 0, sigma_true)
    list(y = rbinom(N, 1, plogis(-0.2 + u[grp])),
         X = matrix(1, N, 1), grp = grp, G = G, N = N)
  }
  ns <- 8L
  nl_sig <- numeric(ns); gb_sig <- numeric(ns)
  for (s in seq_len(ns)) {
    d <- sim(s)
    rt <- list(idx = d$grp, n_groups = d$G, n_coefs = 1L, Z = matrix(1, d$N, 1))
    nl <- tulpa_re_cov_nested(d$y, rep(1L, d$N), d$X, rt, family = "binomial")
    gb <- tulpa_re_cov_gibbs(d$y, rep(1L, d$N), d$X, list(rt), family = "binomial")
    nl_sig[s] <- nl$posterior$mean[nl$posterior$parameter == "sigma_1"]
    gb_sig[s] <- gb$posterior$mean[gb$posterior$parameter == "sigma_1"]
  }
  # the debias moves the estimate UP on the large majority of seeds ...
  expect_gte(sum(gb_sig > nl_sig), ceiling(0.75 * ns))
  # ... on aggregate, and lands closer to the true sigma than the nested body.
  expect_gt(mean(gb_sig), mean(nl_sig))
  expect_lt(abs(mean(gb_sig) - sigma_true), abs(mean(nl_sig) - sigma_true))
})

test_that("re_cov_gibbs mixes the fixed effects of a gaussian (1 + x | g)", {
  skip_on_cran()
  set.seed(1); J <- 30; n <- 300; gi <- sample(J, n, TRUE); x <- rnorm(n)
  S <- matrix(c(1, -.3, -.3, .25), 2)
  B <- MASS::mvrnorm(J, c(0, 0), S)
  d <- data.frame(y = 1 + .5 * x + B[gi, 1] + B[gi, 2] * x + rnorm(n, 0, .3),
                  x, g = factor(gi))
  for (s in 1:2) {
    f <- expect_no_warning(tulpa(y ~ x + (1 + x | g), d, family = "gaussian",
                                 phi = 0.09, mode = "auto",
                                 control = list(seed = s)))
    expect_identical(f$backend, "re_cov_gibbs")
    expect_true(isTRUE(f$convergence$ok))
    expect_gt(f$convergence$ess_bulk_min, 500)
    # lme4::lmer on this fixture: (Intercept) 0.823, x 0.648.
    expect_equal(unname(coef(f)), c(0.823, 0.648), tolerance = 0.05)
  }
})
