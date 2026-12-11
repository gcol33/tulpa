# Correctness (not just PD/shape) for the continuous-spatial marginal
# fixed-effect SE (#225). The areal path (icar/car/bym2) is validated against an
# independent penalized-IRLS + Schur reference; the GP/NNGP path was only
# asserted finite/PD. Here we pin the NNGP builder against an EXACT dense-GP
# reference: with k = n-1 neighbours the Vecchia (NNGP) factorization conditions
# each ordered point on ALL predecessors, so it reproduces the full multivariate
# normal and its precision Q_nngp equals K^{-1} exactly. We check
#   (a) fit$mode[beta] matches the dense reference -> the C++ NNGP kernel the fit
#       maximizes is the exact GP;
#   (b) fit$H_beta matches the dense Schur complement over the field.

# Pre-sorted coords so order(coords) == seq_len(n): nn_order is the identity and
# the obs<->location design Z is I, removing all permutation bookkeeping.
make_full_nngp_spec <- function(coords) {
  n <- nrow(coords); k <- n - 1L
  nn_idx  <- matrix(0L, n, k); nn_dist <- matrix(0, n, k)
  for (i in 2:n) {
    d  <- sqrt((coords[1:(i - 1), 1] - coords[i, 1])^2 +
               (coords[1:(i - 1), 2] - coords[i, 2])^2)
    nc <- min(length(d), k)
    sel <- order(d)[seq_len(nc)]
    nn_idx[i, seq_len(nc)]  <- sel
    nn_dist[i, seq_len(nc)] <- d[sel]
  }
  spec <- spatial_gp(coords = ~ x1 + x2, cov = "exponential", nn = k)
  spec$n_obs <- n; spec$n_spatial <- n; spec$n_unique <- n
  spec$obs_to_loc <- seq_len(n)
  spec$unique_coords <- coords; spec$coords_matrix <- coords
  spec$nn <- k
  spec$neighbor_info <- list(nn_idx = nn_idx, nn_dist = nn_dist,
                             nn_order = seq_len(n), nn_order_inv = seq_len(n))
  spec
}

# Exact dense-GP reference: Q = K^{-1}, K the exponential kernel with the same
# kGpJitter (1e-8) the kernel adds, then a penalized-IRLS mode + Schur of the
# latent block (beta prior precision at the kernel's default N(0, s^2)).
gp_marginal_reference <- function(y, ntr, X, coords, sigma2, phi) {
  n <- nrow(coords); p <- ncol(X)
  D <- as.matrix(dist(coords))
  K <- sigma2 * exp(-D / phi); diag(K) <- sigma2 + 1e-8
  Q <- solve(K)
  Z <- diag(n); M <- cbind(X, Z)
  Qjoint <- rbind(
    cbind(diag(p) / default_sigma_beta()^2, matrix(0, p, n)),
    cbind(matrix(0, n, p), Q))
  th <- rep(0, p + n)
  for (it in seq_len(200)) {
    eta <- as.numeric(M %*% th); pr <- plogis(eta); Wv <- ntr * pr * (1 - pr)
    g <- as.numeric(crossprod(M, y - ntr * pr)) - as.numeric(Qjoint %*% th)
    H <- crossprod(M, Wv * M) + Qjoint
    step <- solve(H, g); th <- th + step
    if (max(abs(step)) < 1e-11) break
  }
  eta <- as.numeric(M %*% th); pr <- plogis(eta); Wv <- ntr * pr * (1 - pr)
  XtWX <- crossprod(X, Wv * X)
  XtWD <- crossprod(X, Wv * Z)
  DtWD <- crossprod(Z, Wv * Z) + Q
  list(beta = th[seq_len(p)], H_beta = XtWX - XtWD %*% solve(DtWD, t(XtWD)) +
         diag(1 / default_sigma_beta()^2, p))
}

test_that("NNGP marginal precision uses the fitted diagonal variance", {
  coords <- cbind(x = c(0, 1, 2), y = c(0, 1, 0))
  spec <- make_full_nngp_spec(coords)
  spec$sigma2_gp <- 1e-7
  spec$phi_gp <- 1
  X <- cbind(1, c(-1, 0, 1))
  phi <- 1e-8
  fit <- tulpa_laplace(y = c(0, 0, 0), n_trials = NULL, re_list = list(),
                       X = X, family = "gaussian",
                       phi = phi, spatial = spec)
  K <- spec$sigma2_gp * exp(-as.matrix(dist(coords)) / spec$phi_gp)
  diag(K) <- diag(K) + 1e-8 + phi
  H <- crossprod(X, solve(K, X))
  expect_lt(max(abs(fit$H_beta - H)) / max(abs(H)), 1e-6)
})

test_that("NNGP field precision follows the fitted order and empty neighbour sets", {
  d <- data.frame(x = c(2, 0, 1), y = c(0, 1, 0))
  spec <- validate_gp(spatial_gp(~ x + y, nn = 2L, scale_coords = FALSE), d)
  s2 <- 1e-7
  K <- s2 * exp(-as.matrix(dist(spec$unique_coords)))
  diag(K) <- diag(K) + 1e-8
  precision <- function() unname(as.matrix(tulpa:::.nngp_precision_Q(spec, s2, 1)))
  expect_equal(precision(), unname(solve(K)), tolerance = 1e-10)
  spec$neighbor_info$nn_idx <- matrix(integer(), 3L, 0L)
  spec$neighbor_info$nn_dist <- matrix(numeric(), 3L, 0L)
  expect_equal(precision(), diag(1 / (s2 + 1e-8), 3L))
})

test_that("nested NNGP inputs resolve the documented Matern default", {
  coords <- cbind(1:3, 3:1)
  block <- function(code) tulpa:::.st_spatial_block(
    "nngp", 1:3, NULL, coords, 2L, code, NULL, NULL, NULL)
  b <- block(eval(formals(fit_st_nested)$cov_type, environment(fit_st_nested)))
  expect_identical(b$cov_type, 4L)
  b$cov_type <- NULL
  expect_identical(tulpa:::.nl_nngp_field_args(b)$cov_type, 4L)
  for (code in 0:4) expect_identical(block(code)$cov_type, code)
  for (bad in list(5L, 1.5, NA_integer_)) {
    expect_error(block(bad), "cov_type")
    b$cov_type <- bad
    expect_error(tulpa:::.nl_nngp_field_args(b), "cov_type")
  }
})

skip_on_cran_budget()

test_that("covariance codes evaluate their closed forms", {
  skip_on_cran_budget()
  d <- 1; sigma2 <- 1; phi <- 1
  x32 <- sqrt(3) * d / phi
  x52 <- sqrt(5) * d / phi
  closed <- c(
    `0` = sigma2 * exp(-d / phi),                                    # exponential
    `1` = sigma2 * (1 + x32) * exp(-x32),                            # matern32
    `2` = sigma2 * exp(-(d / phi)^2),                                # gaussian
    `4` = sigma2 * (1 + x52 + x52 * x52 / 3) * exp(-x52)             # matern52
  )
  for (code in c(0L, 1L, 2L, 4L)) {
    actual <- tulpa:::cpp_gp_cov_value(d, sigma2, phi, code)
    expect_equal(actual, unname(closed[[as.character(code)]]), tolerance = 1e-12)
  }
})

skip_on_cran()

test_that("NNGP marginal H_beta matches the exact dense-GP Schur (#225)", {
  skip_on_cran()
  set.seed(23)
  n <- 12L
  coords <- cbind(runif(n), runif(n))
  coords <- coords[order(coords[, 1], coords[, 2]), , drop = FALSE]  # pre-sorted
  sigma2 <- 0.8; phi <- 0.35

  X <- cbind(1, rnorm(n)); beta_true <- c(-0.3, 0.6)
  ntr <- rep(8L, n)
  y <- rbinom(n, ntr, plogis(as.numeric(X %*% beta_true)))

  spec <- make_full_nngp_spec(coords)
  spec$sigma2_gp <- sigma2; spec$phi_gp <- phi

  fit <- tulpa_laplace(
    y = y, n_trials = ntr, X = X, re_list = list(), family = "binomial",
    spatial = spec, max_iter = 100L, tol = 1e-9, n_threads = 1L,
    return_hessian = TRUE)

  expect_false(is.null(fit$H_beta))
  expect_equal(dim(fit$H_beta), c(ncol(X), ncol(X)))

  ref <- gp_marginal_reference(y, ntr, X, coords, sigma2, phi)
  # (a) same objective -> same mode (kernel Q == exact GP precision).
  expect_lt(max(abs(fit$mode[seq_len(ncol(X))] - ref$beta)), 1e-4)
  # (b) Marginalizing the field yields the dense Schur complement.
  expect_lt(max(abs(fit$H_beta - ref$H_beta)) / max(abs(ref$H_beta)), 1e-4)
})
