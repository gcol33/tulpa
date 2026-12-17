
test_that("pathfinder errors on non-finite init", {
  log_post <- function(theta) {
    if (theta[1] > 100) -Inf else sum(dnorm(theta, log = TRUE))
  }
  expect_error(
    pathfinder(log_post, init = c(200), n_draws = 100L),
    "not finite"
  )
})

test_that("a matrix init needs one row per path", {
  log_post <- function(theta) sum(dnorm(theta, log = TRUE))
  expect_error(pathfinder(log_post, init = matrix(0, 2, 2), n_paths = 3L),
               "one row per path")
})

test_that("the path Gaussian's compact factors equal the sequential BFGS update", {
  # Equation (1) of Zhang et al. (2022) is the compact form of BFGS updates of
  # diag(alpha) by the retained pairs; the sampler of Algorithm 4 draws from
  # it and scores the draws in closed form. Checked with fewer and with more
  # columns in beta (2J) than dimensions.
  set.seed(9)
  d <- 7L
  P <- crossprod(matrix(rnorm(d * d), d)) + diag(d)
  alpha <- runif(d, 0.3, 2)
  theta <- rnorm(d)
  grad <- rnorm(d)
  for (m in c(3L, 5L)) {
    S <- matrix(rnorm(m * d), m)
    Z <- S %*% P
    g <- tulpa:::.pf_gaussian(theta, grad, alpha, S, Z)
    H <- diag(alpha)
    for (j in seq_len(m)) {
      r <- 1 / sum(S[j, ] * Z[j, ])
      V <- diag(d) - r * Z[j, ] %*% t(S[j, ])
      H <- t(V) %*% H %*% V + r * S[j, ] %*% t(S[j, ])
    }
    expect_equal(g$cov, H, tolerance = 1e-10, info = m)
    expect_equal(g$mu, drop(theta + H %*% grad), tolerance = 1e-10, info = m)
    expect_equal(g$logdet, as.numeric(determinant(H)$modulus),
                 tolerance = 1e-10, info = m)
    dr <- tulpa:::.pf_draw(g, 5L)
    direct <- -0.5 * (g$logdet + stats::mahalanobis(dr$phi, g$mu, H) +
                        d * log(2 * pi))
    expect_equal(dr$log_q, direct, tolerance = 1e-10, info = m)
  }
})

test_that("the diagonal recovery keeps only pairs with positive curvature", {
  theta <- rbind(c(0, 0), c(1, 0), c(1, 1), c(2, 1))
  # Gradient of log p = -theta (curvature 1) except along the second step,
  # where the gradient grows: s'z < 0 there.
  grad <- rbind(c(0, 0), c(-1, 0), c(-1, 2), c(-2, 2))
  rec <- tulpa:::.pf_alpha_recover(theta, grad)
  expect_identical(rec$xi, c(TRUE, FALSE, TRUE))
  expect_equal(rec$alpha[2L, ], rec$alpha[1L, ])
})

skip_on_cran_budget()


test_that("pathfinder registers in Tier 2 (Structured)", {
  skip_on_cran_budget()
  expect_true("pathfinder" %in% INFERENCE_TIERS$structured$backends)
  ti <- get_backend_tier("pathfinder")
  expect_equal(ti$tier, 2L)
  expect_equal(ti$name, "Structured")
})

skip_on_cran()

test_that("pathfinder recovers a conjugate-normal posterior", {
  skip_on_cran()
  y <- c(0.6, -0.4)
  prior_var <- 10
  post_var <- 1 / (1 / prior_var + 1)
  post_mean <- y * post_var
  log_post <- function(theta) {
    sum(dnorm(y, theta, 1, log = TRUE)) +
      sum(dnorm(theta, 0, sqrt(prior_var), log = TRUE))
  }
  pf <- pathfinder(log_post, init = c(3, -2), n_draws = 2000L, seed = 201L)

  expect_s3_class(pf, "tulpa_fit")
  expect_equal(pf$inference_tier, 2L)
  expect_equal(pf$backend, "pathfinder")
  expect_true(pf$converged)
  expect_equal(unname(pf$mean), post_mean, tolerance = 1e-4)
  expect_equal(unname(diag(pf$cov)), rep(post_var, 2L), tolerance = 1e-3)
  expect_lt(pf$psis$pareto_k, 0.5)
})

test_that("pathfinder ELBO of a normalized Gaussian target is near zero", {
  skip_on_cran()
  log_post <- function(theta) {
    sum(dnorm(theta, mean = c(1, 2), sd = 1, log = TRUE))
  }
  pf <- pathfinder(log_post, init = c(0, 0), n_draws = 1000L, seed = 202L)
  expect_true(is.finite(pf$elbo))
  expect_lt(abs(pf$elbo), 0.05)
  expect_true(all(is.finite(pf$paths[[1L]]$path_elbo[pf$paths[[1L]]$l_star])))
})

test_that("pathfinder accepts a user-supplied gradient", {
  skip_on_cran()
  log_post <- function(theta) -0.5 * sum(theta^2)
  grad_log_post <- function(theta) -theta
  pf <- pathfinder(log_post, init = c(2, -1),
                   grad_log_posterior = grad_log_post,
                   n_draws = 500L, seed = 203L)
  expect_true(pf$converged)
  expect_true(all(abs(pf$mode) < 1e-6))
  expect_error(pathfinder(log_post, init = c(2, -1),
                          grad_log_posterior = function(t) 1),
               "length 2")
})

test_that("multi-path Pathfinder resamples across the paths' modes", {
  skip_on_cran()
  log_post <- function(t) log(0.5 * dnorm(t, -3, 0.7) + 0.5 * dnorm(t, 3, 0.7))
  pf <- pathfinder(log_post, init = matrix(c(-1, 1, -5, 5), ncol = 1L),
                   n_paths = 4L, n_draws = 4000L, seed = 4L)
  expect_length(pf$paths, 4L)
  expect_gt(mean(pf$draws > 0), 0.4)
  expect_lt(mean(pf$draws > 0), 0.6)
  expect_true(is.finite(pf$psis$pareto_k))
  expect_equal(nrow(pf$draws), 4000L)
})

test_that("pathfinder fit works with generic methods", {
  skip_on_cran()
  log_post <- function(theta) sum(dnorm(theta, log = TRUE))
  pf <- pathfinder(log_post, init = c(1, 1), n_draws = 500L, seed = 204L)
  expect_no_error(coef(pf))
  expect_no_error(summary(pf))
  expect_no_error(vcov(pf))
})

test_that("a Gaussian covering zero-density regions has minus-infinite ELBO", {
  skip_on_cran()
  target <- function(z) if (abs(z) <= 1) dnorm(z, log = TRUE) else -Inf
  pf <- pathfinder(target, init = 0.5, n_draws = 200L, seed = 12L)
  expect_true(any(pf$log_prob == -Inf))
  expect_identical(pf$elbo, -Inf)
})
