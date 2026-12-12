
test_that("moran_i matches its closed form on a four-point line", {
  # S0 = 2 * (3 + 2/2 + 1/3) = 26/3. Only the endpoints contribute
  # to x' W x = -2/3, and x' x = 2.
  x <- c(1, 0, 0, -1)
  coords <- matrix(0:3, ncol = 1L)
  res <- moran_i(x, coords, weights = "inverse")
  expect_equal(as.numeric(res$statistic), -2 / 13, tolerance = 1e-12)
  expect_equal(as.numeric(res$parameter), -1 / 3, tolerance = 1e-12)
  expect_error(moran_i(c(1, 0, -1), matrix(0:2)), "at least 4")
})

test_that("Moran inference uses the permutation variance even on nearly equal distances", {
  coords <- diag(4)
  x <- c(1, -2, 3, -2)
  expect_equal(moran_i(x, coords, "knn", k = 3, alternative = "greater")$p.value, 1)
  coords[1, 2] <- 1e-6
  W <- 1 / as.matrix(dist(coords))
  diag(W) <- 0
  perm <- as.matrix(expand.grid(rep(list(seq_along(x)), length(x))))
  perm <- perm[apply(perm, 1, anyDuplicated) == 0L, ]
  values <- apply(perm, 1, function(i)
    4 * sum(x[i] * (W %*% x[i])) / (sum(W) * sum(x^2)))
  observed <- 4 * sum(x * (W %*% x)) / (sum(W) * sum(x^2))
  z <- (observed - mean(values)) / sqrt(mean((values - mean(values))^2))
  for (scale in c(1, 1e100, 1e-100)) {
    expect_equal(moran_i(x * scale, coords)$p.value, 2 * pnorm(-abs(z)),
                 tolerance = 1e-8)
  }
})

test_that("moran_i sign tracks the spatial pattern", {
  set.seed(3)
  coords <- as.matrix(expand.grid(x = 1:6, y = 1:6))
  # Smooth gradient -> strong positive autocorrelation.
  grad <- coords[, 1] + coords[, 2]
  expect_gt(as.numeric(moran_i(grad, coords, weights = "inverse")$statistic), 0.2)
  # Checkerboard -> negative autocorrelation under nearest-neighbour weights.
  checker <- ifelse((coords[, 1] + coords[, 2]) %% 2 == 0, 1, -1)
  expect_lt(as.numeric(moran_i(checker, coords, weights = "knn", k = 4L)$statistic), 0)
})

skip_on_cran_budget()
# Known-answer coverage for the generic DHARMa/spdep-equivalent diagnostics
# (#224). These exported statistics previously shipped with no test at all; a
# sign or coefficient slip in the hand-transcribed Moran randomization variance
# or the Durbin-Watson statistic would have returned wrong p-values with every
# plumbing test still green. The closed-form checks below need no reference
# package (they hand-compute the statistic); the reference cross-checks run only
# where spdep / lmtest are installed.

test_that("durbin_watson matches its closed form on a hand-computed vector", {
  skip_on_cran_budget()
  x <- c(1, 2, 1, 2, 1)                    # strongly alternating -> DW near 4
  e <- x - mean(x)                         # centred residuals
  dw_expected <- sum(diff(e)^2) / sum(e^2) # = 4 / 1.2 = 10/3
  r1_expected <- 1 - dw_expected / 2       # = -2/3

  res <- durbin_watson(x)
  expect_equal(as.numeric(res$statistic), 10 / 3, tolerance = 1e-12)
  expect_equal(as.numeric(res$parameter), -2 / 3, tolerance = 1e-12)

  # Alternating residuals are negative autocorrelation: the one-sided "greater"
  # (positive autocorrelation) alternative should return a large p-value.
  expect_gt(durbin_watson(x, alternative = "greater")$p.value, 0.9)
})

skip_on_cran()

test_that("moran_i agrees with spdep::moran where available", {
  skip_on_cran()
  skip_if_not_installed("spdep")
  set.seed(5)
  coords <- as.matrix(expand.grid(x = 1:6, y = 1:6))
  x <- rnorm(nrow(coords)) + 0.3 * (coords[, 1] + coords[, 2])

  D <- as.matrix(dist(coords)); Wm <- 1 / D; diag(Wm) <- 0; Wm[!is.finite(Wm)] <- 0
  # Keep the raw inverse-distance weights unstandardized, matching moran_i
  # (S0 = sum(W)); a row-standardized listw would change the statistic.
  lw <- suppressWarnings(spdep::mat2listw(Wm, style = "M"))
  ref <- spdep::moran(x, lw, n = length(x), S0 = spdep::Szero(lw))

  got <- moran_i(x, coords, weights = "inverse")
  expect_equal(as.numeric(got$statistic), ref$I, tolerance = 1e-8)
})

test_that("durbin_watson statistic agrees with lmtest::dwtest where available", {
  skip_on_cran()
  skip_if_not_installed("lmtest")
  set.seed(9)
  n <- 40L
  e <- as.numeric(arima.sim(list(ar = 0.6), n = n))
  ref <- lmtest::dwtest(e ~ 1)             # intercept-only: residuals are e - mean
  got <- durbin_watson(e)
  expect_equal(as.numeric(got$statistic), as.numeric(ref$statistic), tolerance = 1e-8)
})
