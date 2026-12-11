# A tgmrf block's prior is N(mu(theta), Q(theta)^-1). The mean reaches every
# nested-Laplace solve as the linear term Q mu of the block's prior, and the
# latent slots hold the field itself, mean included.
#
# Two references. A gaussian response makes the Laplace marginal exact, so each
# cell has a closed form. And a block with mean m is the zero-mean block under
# the row offset m[obs_idx], with the field shifted by m: that identity holds
# for any family and any read of the latent state.

.tgm_ldmvn <- function(y, mu, S) {
  R <- chol(S)
  z <- backsolve(R, y - mu, transpose = TRUE)
  -0.5 * length(y) * log(2 * pi) - sum(log(diag(R))) - 0.5 * sum(z^2)
}

.tgm_fixture <- function() {
  set.seed(17)
  J <- 8L; n <- 60L
  oi <- sample(seq_len(J), n, TRUE)
  x <- stats::rnorm(n)
  shift <- c(rep(4, J / 2), rep(-4, J / 2))
  y <- as.numeric(0.3 + 0.5 * x + (shift + stats::rnorm(J, 0, 0.5))[oi] +
                    stats::rnorm(n, 0, sqrt(0.5)))
  Zo <- matrix(0, n, J); Zo[cbind(seq_len(n), oi)] <- 1
  list(J = J, n = n, oi = oi, X = cbind(int = 1, x = x), y = y, phi = 0.5,
       shift = shift, Zo = Zo,
       A = methods::as(Matrix::Diagonal(J), "CsparseMatrix"))
}

.tgm_block <- function(f, mu = NULL) {
  tgmrf(Q = function(th) methods::as(exp(-2 * th[1]) * f$A, "CsparseMatrix"),
        prior = function(th) stats::dnorm(th[1], 0, 1, log = TRUE),
        mu = mu, init = c(ls = 0), obs_idx = f$oi,
        grid_span = list(lower = -2, upper = 2), n_grid = 9L)
}

# Exact log marginal of the gaussian model at `th`, the field mean `m`, with
# the engine's default fixed-effect prior.
.tgm_exact <- function(f, th, m) {
  sd_beta <- tulpa:::.tulpa_prior_sd("laplace")
  .tgm_ldmvn(f$y, as.numeric(f$Zo %*% m),
             f$phi * diag(f$n) + sd_beta^2 * f$X %*% t(f$X) +
               exp(2 * th) * f$Zo %*% t(f$Zo)) +
    stats::dnorm(th, 0, 1, log = TRUE)
}

.tgm_fit <- function(f, blk, y = f$y, offset = NULL) {
  tulpa_nested_laplace(y, rep(1L, f$n), f$X, prior = blk, family = "gaussian",
                       phi = f$phi, offset = offset,
                       control = list(progress = FALSE, axis_refine = "none"))
}

test_that("a tgmrf mean reaches every cell of the nested-Laplace grid", {
  skip_if_fast()
  f <- .tgm_fixture()
  fit <- .tgm_fit(f, .tgm_block(f, function(th) f$shift))
  tg <- as.numeric(fit$theta_grid)
  solved <- is.finite(fit$log_marginal)
  exact <- vapply(tg, function(t) .tgm_exact(f, t, f$shift), numeric(1))
  expect_true(all(solved[tg <= 0.5]))
  expect_equal(fit$log_marginal[solved], exact[solved], tolerance = 1e-8)
  expect_equal(fit$log_marginal[match(c(0, 0.5), tg)], c(-86.23204, -89.36815),
               tolerance = 1e-6)
  expect_equal(exact[match(c(1, 1.5, 2), tg)], c(-93.08834, -97.23859, -101.78542),
               tolerance = 1e-6)
  w <- exp(exact - max(exact))
  expect_equal(as.numeric(fit$theta_mean), sum(w * tg) / sum(w), tolerance = 1e-3)
  expect_equal(as.numeric(fit$theta_mean), -1.0556, tolerance = 1e-3)
})

test_that("a theta-dependent tgmrf mean is read at each cell's own theta", {
  skip_if_fast()
  f <- .tgm_fixture()
  mean_at <- function(th) f$shift * (1 + 0.25 * th[1])
  fit <- .tgm_fit(f, .tgm_block(f, mean_at))
  tg <- as.numeric(fit$theta_grid)
  solved <- is.finite(fit$log_marginal)
  exact <- vapply(tg, function(t) .tgm_exact(f, t, mean_at(t)), numeric(1))
  expect_gt(sum(solved), 3L)
  expect_equal(fit$log_marginal[solved], exact[solved], tolerance = 1e-8)
})

test_that("a zero tgmrf mean is bit-identical to the block without one", {
  skip_if_fast()
  f <- .tgm_fixture()
  none <- .tgm_fit(f, .tgm_block(f))
  zero <- .tgm_fit(f, .tgm_block(f, function(th) numeric(f$J)))
  for (nm in c("log_marginal", "modes", "weights", "theta_mean", "theta_grid")) {
    expect_identical(zero[[nm]], none[[nm]], info = nm)
  }
})

test_that("a tgmrf mean is the zero-mean block under an offset, field shifted", {
  skip_if_fast()
  f <- .tgm_fixture()
  set.seed(4)
  m <- c(1.2, -0.7, 0.4, 0, -1.5, 0.9, 0.3, -0.2)
  y <- stats::rpois(f$n, exp(0.2 + 0.3 * f$X[, "x"] + (m + stats::rnorm(f$J, 0, 0.4))[f$oi]))
  theta <- matrix(c(-1.5, -0.5, 0.25), ncol = 1L, dimnames = list(NULL, "ls"))
  cells <- function(blk, offset = NULL, sparse = FALSE) {
    .nl_cells(y, f$X, blk, theta, family = "poisson", offset = offset,
              force_sparse = sparse)
  }
  with_mean <- cells(.tgm_block(f, function(th) m))
  as_offset <- cells(.tgm_block(f), offset = m[f$oi])
  z <- ncol(f$X) + seq_len(f$J)
  expect_false(isTRUE(all.equal(with_mean$log_marginal, cells(.tgm_block(f))$log_marginal)))
  expect_equal(with_mean$log_marginal, as_offset$log_marginal, tolerance = 1e-8)
  expect_equal(with_mean$modes[, -z], as_offset$modes[, -z], tolerance = 1e-6)
  expect_equal(with_mean$modes[, z], sweep(as_offset$modes[, z], 2L, m, `+`),
               tolerance = 1e-6)
  expect_equal(with_mean$fitted_eta, as_offset$fitted_eta, tolerance = 1e-6)

  sparse <- cells(.tgm_block(f, function(th) m), sparse = TRUE)
  expect_equal(sparse$log_marginal, with_mean$log_marginal, tolerance = 1e-8)
  expect_equal(sparse$modes, with_mean$modes, tolerance = 1e-6)
})

test_that("latent_effects() and the linear predictor carry the tgmrf mean", {
  skip_if_fast()
  f <- .tgm_fixture()
  d <- data.frame(y = f$y, x = f$X[, "x"], off = f$shift[f$oi])
  ctl <- list(progress = FALSE, axis_refine = "none")
  blk_mean <- .tgm_block(f, function(th) f$shift); blk_mean$name <- "z"
  blk_zero <- .tgm_block(f);                       blk_zero$name <- "z"
  fit_mean <- suppressWarnings(tulpa(y ~ x + latent(blk_mean), data = d,
    family = "gaussian", phi = f$phi, mode = "auto", control = ctl))
  fit_zero <- suppressWarnings(tulpa(y ~ x + latent(blk_zero) + offset(off), data = d,
    family = "gaussian", phi = f$phi, mode = "auto", control = ctl))
  expect_equal(coef(fit_mean), coef(fit_zero), tolerance = 1e-6)
  le_mean <- latent_effects(fit_mean, "z")
  le_zero <- latent_effects(fit_zero, "z")
  expect_equal(le_mean$estimate, le_zero$estimate + f$shift, tolerance = 1e-6)
  expect_equal(le_mean$sd, le_zero$sd, tolerance = 1e-6)
  expect_equal(posterior_linpred(fit_mean, summary = TRUE)$estimate,
               posterior_linpred(fit_zero, summary = TRUE)$estimate,
               tolerance = 1e-6)
  expect_equal(as.numeric(fitted(fit_mean)), as.numeric(fitted(fit_zero)),
               tolerance = 1e-6)
})

test_that("the tgmrf adapters read the mean through the Laplace marginal", {
  skip_if_fast()
  f <- .tgm_fixture()
  blk <- .tgm_block(f, function(th) f$shift)
  exact_mode <- stats::optimize(function(t) -.tgm_exact(f, t, f$shift), c(-3, 3))$minimum
  vi <- tulpa_tgmrf(f$y, rep(1L, f$n), f$X, blk, family = "gaussian",
                    phi = f$phi, mode = "vi", control = list(n_draws = 200L))
  expect_equal(as.numeric(vi$mode_theta), exact_mode, tolerance = 1e-3)
  expect_equal(as.numeric(vi$mode_theta), -1.0019, tolerance = 1e-3)
})
