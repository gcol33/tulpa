test_that("a covariate named log_phi is distinct from the sampled precision", {
  draws <- cbind(log_phi = 1:3, log_phi = log(c(7, 9, 6)))
  fit <- tulpa:::.nuts_attach_phi(list(draws = draws), "beta")
  expect_equal(fit$phi_draws, c(7, 9, 6))
  expect_equal(tulpa:::.tulpa_phi_draws(fit, list(family = "beta"), NULL,
                                         2L, c(3L, 1L)), c(6, 7))
})

test_that("tulpa_nuts_beta rejects y outside (0, 1)", {
  X <- cbind(1, runif(5))
  expect_error(
    tulpa_nuts_beta(y = c(0, 0.2, 0.4, 0.6, 0.8), X = X, control = list(n_iter = 50L, n_warmup = 25L, seed = 1L)),
    "strictly in"
  )
  expect_error(
    tulpa_nuts_beta(y = c(0.1, 0.3, 0.5, 0.7, 1), X = X, control = list(n_iter = 50L, n_warmup = 25L, seed = 1L)),
    "strictly in"
  )
})

test_that("tulpa_nuts_beta rejects bad prior SDs", {
  X <- cbind(1, runif(5))
  y <- c(0.1, 0.3, 0.5, 0.7, 0.9)
  expect_error(tulpa_nuts_beta(y, X, beta_prior = list(mean = 0, sd = -1),
                               control = list(n_iter = 50L, n_warmup = 25L, seed = 1L)),
               "positive scalar")
  expect_error(tulpa_nuts_beta(y, X, log_phi_prior_sd = 0,
                               control = list(n_iter = 50L, n_warmup = 25L, seed = 1L)),
               "log_phi_prior_sd")
})

skip_on_cran()

test_that("tulpa_nuts_beta recovers parameters on simulated data", {
  skip_if_not_slow()
  set.seed(2026)
  N <- 400
  x <- runif(N, -2, 2)
  beta_true <- c(0.3, -0.9)
  phi_true  <- 25
  eta <- beta_true[1] + beta_true[2] * x
  mu  <- plogis(eta)
  y   <- rbeta(N, mu * phi_true, (1 - mu) * phi_true)
  y   <- pmin(pmax(y, 1e-6), 1 - 1e-6)

  fit <- tulpa_nuts_beta(
    y = y, X = model.matrix(~ x),
    control = list(n_iter = 1000L, n_warmup = 500L, seed = 2026L)
  )

  draws <- fit$draws
  beta1_post <- mean(draws[, "(Intercept)"])
  beta2_post <- mean(draws[, "x"])
  phi_post   <- fit$phi_summary[["mean"]]

  expect_lt(abs(beta1_post - beta_true[1]), 0.1)
  expect_lt(abs(beta2_post - beta_true[2]), 0.1)
  expect_lt(abs(phi_post - phi_true) / phi_true, 0.20)

  # Sanity on the sampler itself.
  expect_true(mean(fit$accept_prob) > 0.5)
  expect_true(sum(fit$divergent) < 0.05 * length(fit$divergent))
})

test_that("tulpa_nuts_beta agrees with tulpa_laplace_beta in mean", {
  skip_if_not_slow()
  set.seed(11)
  N <- 500
  x <- runif(N, -1.5, 1.5)
  eta <- 0.5 - 1.2 * x
  mu  <- plogis(eta)
  y   <- rbeta(N, mu * 30, (1 - mu) * 30)
  y   <- pmin(pmax(y, 1e-6), 1 - 1e-6)

  X   <- model.matrix(~ x)
  fit_l <- tulpa_laplace_beta(y = y, X = X)
  fit_n <- tulpa_nuts_beta(y = y, X = X,
                           control = list(n_iter = 1500L, n_warmup = 750L, seed = 11L))

  beta_l <- fit_l$mode[1:2]
  beta_n <- colMeans(fit_n$draws[, c("(Intercept)", "x")])

  # Posterior means under a weak prior should be close to the Laplace mode
  # for a well-identified GLM. Allow a generous slack to avoid flake on the
  # 750-iter warmup.
  expect_lt(abs(beta_l[1] - beta_n[1]), 0.05)
  expect_lt(abs(beta_l[2] - beta_n[2]), 0.05)
  expect_lt(abs(fit_l$phi - fit_n$phi_summary[["mean"]]) / fit_l$phi, 0.10)
})

test_that("beta predictive scores use each draw's precision", {
  skip_on_cran()
  y <- c(.1, .12, .22, .28, .35, .26, .41, .55, .45, .2)
  X <- matrix(1, length(y), 1L, dimnames = list(NULL, "intercept"))
  f <- tulpa_nuts_beta(y, X, control = list(n_iter = 160L, n_warmup = 80L, seed = 7L))
  mu <- plogis(f$draws[, 1L])
  phi <- exp(f$draws[, "log_phi"])
  expected <- vapply(y, function(v) dbeta(v, mu * phi, (1 - mu) * phi, log = TRUE),
                     numeric(length(mu)))
  expect_equal(unname(pointwise_loglik(f)), expected, tolerance = 1e-10)
  expect_equal(f$n_max_treedepth, sum(f$treedepth >= 10L))
})
