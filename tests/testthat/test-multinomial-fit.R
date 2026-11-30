# Multinomial (nominal K-class) logistic regression via Laplace (gcol33/tulpa C7).
# The per-observation kernel is FD-validated in test-multinomial-logit.R; here the
# driver that assembles it into the joint Newton + Laplace fit is validated by
# recovering the baseline-category coefficients from simulated data.

skip_on_cran()

test_that("tulpa_multinomial recovers baseline-category coefficients", {
  skip_on_cran()
  set.seed(2)
  n <- 900L; x <- rnorm(n)
  b1 <- c(0.5, 1.0); b2 <- c(-0.3, -0.8)          # classes 1, 2 vs baseline 3
  eta <- cbind(b1[1] + b1[2] * x, b2[1] + b2[2] * x)
  P <- cbind(exp(eta), 1); P <- P / rowSums(P)
  y <- factor(vapply(seq_len(n),
                     function(i) sample.int(3L, 1L, prob = P[i, ]), integer(1)))
  d <- data.frame(y = y, x = x)

  fit <- tulpa_multinomial(y ~ x, data = d)
  expect_s3_class(fit, "tulpa_multinomial")
  expect_true(is.finite(fit$log_marginal))
  expect_true(fit$converged)
  expect_equal(fit$baseline, "3")

  cf <- coef(fit)
  expect_lt(abs(cf[["1:(Intercept)"]] - b1[1]), 0.25)
  expect_lt(abs(cf[["1:x"]]           - b1[2]), 0.25)
  expect_lt(abs(cf[["2:(Intercept)"]] - b2[1]), 0.25)
  expect_lt(abs(cf[["2:x"]]           - b2[2]), 0.25)
})

test_that("tulpa_multinomial: PD vcov, draws, and 2-level rejection", {
  skip_on_cran()
  set.seed(5)
  n <- 250L; x <- rnorm(n)
  y <- factor(sample(letters[1:3], n, replace = TRUE))
  fit <- tulpa_multinomial(y ~ x, data = data.frame(y = y, x = x))

  V <- vcov(fit)
  expect_true(all(eigen(V, symmetric = TRUE, only.values = TRUE)$values > 0))
  expect_equal(ncol(fit$draws), length(coef(fit)))
  expect_equal(length(coef(fit)), 4L)              # (K-1) * (intercept + x)

  y2 <- factor(sample(letters[1:2], n, replace = TRUE))
  expect_error(
    tulpa_multinomial(y2 ~ x, data = data.frame(y2 = y2, x = x)),
    ">= 3 levels")
})

test_that("multinomial Laplace quantities use the returned coefficients", {
  skip_on_cran()
  d <- data.frame(y = factor(rep(c("a", "b", "c"), c(8, 3, 2))))
  sd <- 2.5
  f <- tulpa_multinomial(y ~ 1, d, beta_prior = list(sd = sd),
                         control = list(max_iter = 1L, tol = 100, n_draws = 2L))
  beta <- unname(coef(f))
  p <- exp(c(beta, 0))
  p <- p / sum(p)
  p_nb <- p[1:2]
  info <- nrow(d) * (diag(p_nb) - tcrossprod(p_nb)) + diag(1 / sd^2, 2L)
  expect_equal(unname(vcov(f)), solve(info))
  expected <- sum(log(p[as.integer(d$y)])) + sum(dnorm(beta, sd = sd, log = TRUE)) +
    log(2 * pi) - sum(log(diag(chol(info))))
  expect_equal(f$log_marginal, expected)
})
