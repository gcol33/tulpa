
test_that("a family's registered mean applies the documented clamps", {
  expect_true(all(.family_ops("binomial")$mean(c(-50, 50)) > 0 &
                    .family_ops("binomial")$mean(c(-50, 50)) < 1))
  expect_true(all(.family_ops("poisson")$mean(c(-50, 50)) >= 1e-8))
})

test_that("response moments retain small positive rates and variances", {
  expect_equal(family_response_mean(-30, "poisson") / exp(-30), 1)
  for (family in c("lognormal", "lognormal_log")) {
    eta <- if (family == "lognormal") 1 else 0
    expect_equal(family_variance(eta, family, phi = 1e-20) / (exp(2) * 1e-20), 1)
  }
  expect_equal(family_variance(-800, "lognormal", phi = 800), 1)
})

test_that("rare positive counts are sampled from their conditional distribution", {
  set.seed(17)
  size <- 1e-18
  draws <- family_sample(rep(0, 1024), "truncated_neg_binomial_2", phi = size)
  expect_true(all(is.finite(draws) & draws >= 1))
  pos <- -expm1(-size * log1p(1 / size))
  tail <- pnbinom(1e9, size, mu = 1, lower.tail = FALSE) / pos
  expect_lt(abs(mean(draws > 1e9) - tail), 0.06)
})

skip_on_cran_budget()

test_that("score equals the finite-difference gradient of the log-likelihood", {
  skip_on_cran_budget()
  h <- 1e-6
  fd_score <- function(eta, y, family, n_trials = NULL, phi = 1) {
    vapply(seq_along(eta), function(i) {
      ep <- eta; em <- eta; ep[i] <- ep[i] + h; em[i] <- em[i] - h
      (family_loglik(ep, y, family, n_trials, phi)[i] -
         family_loglik(em, y, family, n_trials, phi)[i]) / (2 * h)
    }, numeric(1))
  }
  eta <- c(-1.3, -0.4, 0.2, 0.9, 1.6)

  n <- rep(12L, length(eta)); y <- c(2, 4, 6, 9, 11)
  expect_equal(family_score_eta(eta, y, "binomial", n_trials = n),
               fd_score(eta, y, "binomial", n), tolerance = 1e-5)

  yp <- c(0, 1, 2, 3, 6)
  expect_equal(family_score_eta(eta, yp, "poisson"),
               fd_score(eta, yp, "poisson"), tolerance = 1e-5)

  expect_equal(family_score_eta(eta, yp, "neg_binomial_2", phi = 3),
               fd_score(eta, yp, "neg_binomial_2", phi = 3), tolerance = 1e-5)

  yg <- c(-1.1, -0.5, 0.3, 1.0, 1.5)
  expect_equal(family_score_eta(eta, yg, "gaussian", phi = 0.5),
               fd_score(eta, yg, "gaussian", phi = 0.5), tolerance = 1e-5)

  yb <- c(0.15, 0.35, 0.55, 0.72, 0.85)
  expect_equal(family_score_eta(eta, yb, "beta", phi = 6),
               fd_score(eta, yb, "beta", phi = 6), tolerance = 1e-5)

  yga <- c(0.4, 0.8, 1.2, 2.0, 3.1)
  expect_equal(family_score_eta(eta, yga, "gamma", phi = 2.5),
               fd_score(eta, yga, "gamma", phi = 2.5), tolerance = 1e-5)

  yig <- c(0.5, 0.9, 1.3, 1.8, 2.4)
  expect_equal(family_score_eta(eta, yig, "inverse_gaussian", phi = 0.6),
               fd_score(eta, yig, "inverse_gaussian", phi = 0.6), tolerance = 1e-5)

  nn <- rep(15L, length(eta)); ybb <- c(2, 5, 7, 10, 13)
  expect_equal(family_score_eta(eta, ybb, "beta_binomial", n_trials = nn, phi = 6),
               fd_score(eta, ybb, "beta_binomial", n_trials = nn, phi = 6),
               tolerance = 1e-5)

  yt <- c(-0.8, 0.1, 0.6, 1.4, 2.2)
  expect_equal(family_score_eta(eta, yt, "t", phi = 0.9),
               fd_score(eta, yt, "t", phi = 0.9), tolerance = 1e-5)
})

test_that("glmm_weights is unchanged by the registry refactor", {
  skip_on_cran_budget()
  eta <- seq(-2, 2, length.out = 9)
  n <- rep(7L, length(eta))
  # reference: the historical inline formulas
  ref_binom <- { mu <- pmin(pmax(plogis(eta), 1e-8), 1 - 1e-8); n * mu * (1 - mu) }
  ref_pois  <- pmax(exp(eta), 1e-8)
  ref_nb    <- { mu <- pmax(exp(eta), 1e-8); mu * 2 / (mu + 2) }
  ref_beta  <- {
    mu <- pmin(pmax(plogis(eta), 1e-7), 1 - 1e-7); dmu <- mu * (1 - mu)
    tg <- trigamma(mu * 5) + trigamma((1 - mu) * 5); 5 * 5 * tg * dmu * dmu
  }
  expect_equal(glmm_weights(eta, "binomial", n_trials = n), ref_binom, tolerance = 1e-12)
  expect_equal(glmm_weights(eta, "poisson"), ref_pois, tolerance = 1e-12)
  expect_equal(glmm_weights(eta, "gaussian"), rep(1, length(eta)))
  # neg_binomial_2 and beta are no longer among these. glmm_weights() returns
  # the weight the ENGINE's Laplace Hessian carries, and the compiled branches
  # of both carry the OBSERVED curvature, not the expected `ref_nb` / `ref_beta`
  # forms (gcol33/tulpa#824, gcol33/tulpa#936); the expected form is still what
  # family_weight() gives.
  expect_equal(family_weight(eta, "neg_binomial_2", phi = 2), ref_nb,
               tolerance = 1e-12)
  expect_equal(glmm_weights(eta, "neg_binomial_2", phi = 2, y = rep(3, length(eta))),
               { mu <- pmax(exp(eta), 1e-8); (3 + 2) * 2 * mu / (mu + 2)^2 },
               tolerance = 1e-12)
  expect_equal(family_weight(eta, "beta", phi = 5), ref_beta, tolerance = 1e-12)
  y_b <- rep(0.3, length(eta))
  expect_equal(glmm_weights(eta, "beta", phi = 5, y = y_b), {
    mu <- pmin(pmax(plogis(eta), 1e-7), 1 - 1e-7); dmu <- mu * (1 - mu)
    g_mu <- 5 * (log(y_b) - log1p(-y_b) - digamma(mu * 5) + digamma((1 - mu) * 5))
    ref_beta - (1 - 2 * mu) * dmu * g_mu
  }, tolerance = 1e-10)
})

test_that("family helpers validate names; glmm_weights errors on unknown family", {
  skip_on_cran_budget()
  expect_error(family_loglik(0, 0, "weibull"), "Unknown family")
  expect_error(.family_ops("nope"), "Unknown family")
  expect_setequal(family_names(),
                  c("binomial", "poisson", "neg_binomial_2", "neg_binomial_1",
                    "truncated_poisson", "truncated_neg_binomial_2",
                    "lognormal", "gaussian", "beta", "gamma",
                    "inverse_gaussian", "beta_binomial", "tweedie", "t"))
  # An unknown family must error rather than silently returning unit weights,
  # which would give wrong SEs for a misspelled family (gcol33/tulpa#152).
  expect_error(glmm_weights(c(0, 1, 2), "weibull"), "[Uu]nknown family")
})

test_that(".family_base resolves the longest family name, not the first prefix", {
  skip_on_cran_budget()
  # Family names are prefixes of one another, so a registration-order scan
  # resolved "beta_binomial" to "beta" and "neg_binomial_2_log" to whichever
  # negative-binomial name came first. Every .family_base-driven validator
  # (phi, counts, compiled, phi2, zi) then applied the wrong family's rules.
  expect_equal(.family_base("beta_binomial"), "beta_binomial")
  expect_equal(.family_base("neg_binomial_2"), "neg_binomial_2")
  expect_equal(.family_base("neg_binomial_1"), "neg_binomial_1")
  expect_equal(.family_base("truncated_neg_binomial_2"),
               "truncated_neg_binomial_2")
  expect_equal(.family_base("truncated_poisson"), "truncated_poisson")
  # Link suffixes still resolve to the base family.
  expect_equal(.family_base("binomial_probit"), "binomial")
  expect_equal(.family_base("beta_binomial_probit"), "beta_binomial")
  # The concrete consequence: a beta-binomial response is count-validated
  # rather than being waved through under beta's rules.
  expect_error(.validate_family_counts("beta_binomial", c(0.5, 1.2)),
               "integer")
})

test_that("the Laplace kernel scores gaussian, lognormal and beta with the clamped density", {
  skip_on_cran_budget()
  terms <- function(y, eta, fam, phi) cpp_family_terms(y, 1L, eta, fam, phi)[["log_lik"]]
  expect_equal(terms(1.3, 0.4, "gaussian", 0.7), dnorm(1.3, 0.4, 0.7, log = TRUE))
  expect_equal(terms(2.1, 0.4, "lognormal", 0.7), dlnorm(2.1, 0.4, 0.7, log = TRUE))
  expect_equal(terms(0.3, 0.8, "beta", 5), dbeta(0.3, plogis(0.8) * 5, (1 - plogis(0.8)) * 5, log = TRUE))
  mu <- 1 - 1e-15
  expect_equal(terms(0.3, 40, "beta", 5), dbeta(0.3, mu * 5, (1 - mu) * 5, log = TRUE))
})

skip_on_cran()
# test-family-loglik.R
# Correctness of the family-ops single source of truth: log-likelihoods must
# agree with R's reference densities, scores must match finite differences of
# the log-likelihood, and the refactored glmm_weights() must be unchanged.

test_that("log-likelihoods match R reference densities", {
  skip_on_cran()
  set.seed(1)
  eta <- seq(-2, 2, length.out = 7)

  # binomial
  n <- rep(10L, length(eta)); y <- rbinom(length(eta), n, plogis(eta))
  mu <- plogis(eta)
  expect_equal(family_loglik(eta, y, "binomial", n_trials = n),
               dbinom(y, n, mu, log = TRUE), tolerance = 1e-10)

  # poisson
  yp <- rpois(length(eta), exp(eta))
  expect_equal(family_loglik(eta, yp, "poisson"),
               dpois(yp, exp(eta), log = TRUE), tolerance = 1e-10)

  # neg_binomial_2 (phi = size)
  phi <- 2.5; ynb <- rnbinom(length(eta), size = phi, mu = exp(eta))
  expect_equal(family_loglik(eta, ynb, "neg_binomial_2", phi = phi),
               dnbinom(ynb, size = phi, mu = exp(eta), log = TRUE),
               tolerance = 1e-10)

  # gaussian (phi = residual variance)
  s2 <- 0.7; yg <- rnorm(length(eta), eta, sqrt(s2))
  expect_equal(family_loglik(eta, yg, "gaussian", phi = s2),
               dnorm(yg, eta, sqrt(s2), log = TRUE), tolerance = 1e-10)

  # beta (phi = precision)
  prec <- 8; mub <- plogis(eta); yb <- rbeta(length(eta), mub * prec, (1 - mub) * prec)
  expect_equal(family_loglik(eta, yb, "beta", phi = prec),
               dbeta(yb, mub * prec, (1 - mub) * prec, log = TRUE),
               tolerance = 1e-10)

  # gamma (phi = shape), log link
  sh <- 3.0; mug <- exp(eta); yga <- rgamma(length(eta), shape = sh, rate = sh / mug)
  expect_equal(family_loglik(eta, yga, "gamma", phi = sh),
               dgamma(yga, shape = sh, rate = sh / mug, log = TRUE),
               tolerance = 1e-10)

  # inverse_gaussian (phi = dispersion), log link
  if (requireNamespace("statmod", quietly = TRUE)) {
    disp <- 0.5; mui <- exp(eta)
    yig <- statmod::rinvgauss(length(eta), mean = mui, dispersion = disp)
    expect_equal(family_loglik(eta, yig, "inverse_gaussian", phi = disp),
                 statmod::dinvgauss(yig, mean = mui, dispersion = disp, log = TRUE),
                 tolerance = 1e-10)
  }

  # beta_binomial (phi = precision, n = trials): as phi -> Inf the intra-class
  # correlation vanishes and it collapses to the binomial -- a non-circular check.
  nn <- rep(15L, length(eta)); pb <- plogis(eta)
  ybb <- rbinom(length(eta), nn, pb)
  expect_equal(family_loglik(eta, ybb, "beta_binomial", n_trials = nn, phi = 1e7),
               dbinom(ybb, nn, pb, log = TRUE), tolerance = 1e-2)

  # Student-t location-scale (phi = scale, df fixed): matches base dt scaled by
  # 1/phi (change of variable), a non-circular reference.
  nu <- 4; sc <- 0.7; yt <- eta + sc * rt(length(eta), df = nu)
  expect_equal(family_loglik(eta, yt, "t", phi = sc),
               dt((yt - eta) / sc, df = nu, log = TRUE) - log(sc),
               tolerance = 1e-10)
})

test_that("large inverse-Gaussian means preserve support and the Laplace transform", {
  set.seed(13)
  mu <- 1e8
  draws <- family_sample(rep(log(mu), 10000), "inverse_gaussian", phi = 1)
  expect_true(all(is.finite(draws) & draws > 0))
  # E[exp(-Y)] with unit shape, rationalized at large mu.
  ref <- exp(-2 * mu / (1 + sqrt(1 + 2 * mu^2)))
  expect_lt(abs(mean(exp(-draws)) - ref), 0.015)
})
