test_that("a shared field and coefficients reproduce the joint covariance", {
  skip_on_cran()
  x <- rep(c(0, 0, 1, 2), 3)
  X <- cbind(one = 1, x = x)
  g <- rep(1:3, each = 4)
  A <- cbind(X, diag(3)[g, ])
  V <- solve(crossprod(A) + diag(c(1, 1, 1, 1, 1)))
  f <- tulpa_nested_laplace(x, rep(1L, 12), X, family = "gaussian",
    beta_prior = list(sd = 1), prior = list(type = "iid", obs_idx = g,
      n_units = 3L, sigma_grid = 1), control = list(diagnose_k = FALSE))
  eta <- posterior_linpred(f, ndraws = 30000L, seed = 43L)
  expect_null(attr(eta, "marginal_only"))
  expect_identical(eta[, 1], eta[, 2])
  expect_equal(cov(eta)[1, 3], (A %*% V %*% t(A))[1, 3], tolerance = 0.02)
  f$field_solve <- NULL
  expect_identical(attr(posterior_linpred(f), "marginal_only"), "linear predictor")
  expect_identical(attr(posterior_predict(f), "marginal_only"), "linear predictor")
})

test_that("two Gaussian grid cells retain within and between-cell covariance", {
  skip_on_cran()
  X <- matrix(1, 6, 1)
  g <- rep(1:2, each = 3)
  A <- cbind(X, diag(2)[g, ])
  y <- c(1, 2, 1, -2, -1, -1)
  sig <- c(0.25, 1.5)
  f <- tulpa_nested_laplace(y, rep(1L, 6), X, family = "gaussian",
    beta_prior = list(sd = 1), prior = list(type = "iid", obs_idx = g,
      n_units = 2L, sigma_grid = sig),
    control = list(diagnose_k = FALSE, axis_refine = "none", auto_recenter = FALSE))
  V <- lapply(sig, function(s) A %*%
    solve(crossprod(A) + diag(c(1, rep(1 / s^2, 2)))) %*% t(A))
  mu <- vapply(V, function(C) as.numeric(C %*% y), numeric(6))
  centre <- as.numeric(mu %*% f$weights)
  ref <- Reduce(`+`, lapply(1:2, function(i)
    f$weights[i] * (V[[i]] + tcrossprod(mu[, i] - centre))))
  dr <- posterior_linpred(f, ndraws = 30000L, seed = 207)
  expect_identical(dr[, 1], dr[, 3])
  expect_lt(max(abs(cov(dr) - ref)), 0.015)
})
