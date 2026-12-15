# tulpa(y ~ x, data = long, factors = latent_factor(n, unit =, response =)):
# one joint arm per response level, the factors as lf blocks over the units.
# Recovery is read on Lambda Lambda', which a rotation, a sign flip or a
# rescaling of the factors leaves unchanged.

.fac_sim <- function(seed, S, Lam, b0, b1, miss = 0) {
  set.seed(seed)
  K <- nrow(Lam); F_ <- ncol(Lam)
  U <- matrix(rnorm(S * F_), S, F_)
  x <- rnorm(S)
  d <- expand.grid(site = factor(seq_len(S)),
                   species = factor(paste0("sp", seq_len(K))))
  s <- as.integer(d$site); k <- as.integer(d$species)
  d$x <- x[s]
  eta <- b0[k] + b1[k] * d$x +
    rowSums(U[s, , drop = FALSE] * Lam[k, , drop = FALSE])
  d$y <- rpois(nrow(d), exp(eta))
  if (miss > 0) d <- d[-sample.int(nrow(d), round(miss * nrow(d))), ]
  d[sample.int(nrow(d)), ]
}

.fac_Lam <- cbind(c(0.9, 0.6, -0.5, 0.4, 0.7, -0.3),
                  c(0, 0.8, 0.5, -0.6, 0.3, 0.5))
.fac_b0 <- c(1, 0.5, 1.2, 0.2, 0.8, 0.6)
.fac_b1 <- c(0.3, -0.2, 0.5, 0, 0.4, 0.1)
.fac_spec <- function(...) latent_factor(2, unit = "site", response = "species",
                                         ...)

test_that("latent_factor() builds and checks the shared specification", {
  sp <- latent_factor(2, unit = "site", response = "species")
  expect_s3_class(sp, "tulpa_latent")
  expect_identical(sp$n_factors, 2L)
  expect_identical(sp[c("unit", "response")], list(unit = "site",
                                                   response = "species"))
  expect_null(sp$prior)
  expect_null(sp$constraint)
  expect_identical(latent_factor(constraint = "first_zero")$constraint,
                   "first_zero")
  expect_output(print(sp), "Unit column: site")
  expect_error(latent_factor(0), "positive integer")
  expect_error(latent_factor(Inf), "positive integer")
  expect_error(latent_factor(unit = 3), "`unit`")
  expect_error(latent_factor(prior = list(sd = 1)), "prior object")
  expect_error(latent_factor(constraint = "none"), "should be one of")
})

test_that("tulpa(factors =) refuses what its arms do not carry", {
  d <- .fac_sim(1L, S = 10L, .fac_Lam, .fac_b0, .fac_b1)
  d$g <- factor(rep(1:2, length.out = nrow(d)))
  fit_with <- function(..., formula = y ~ x, spec = .fac_spec())
    tulpa(formula, data = d, family = "poisson", factors = spec, ...)
  expect_error(fit_with(mode = "hmc"), "mode")
  expect_error(fit_with(formula = y ~ x + (1 | g)), "random-effect terms")
  expect_error(fit_with(formula = y ~ x + offset(log(x^2))), "an offset")
  expect_error(fit_with(weights = rep(1, nrow(d))), "`weights`")
  expect_error(fit_with(ziformula = ~ 1), "`ziformula`")
  expect_error(fit_with(spatiotemporal = list()), "`spatiotemporal`")
  expect_error(fit_with(spec = .fac_spec(shared = FALSE)), "shared")
  expect_error(fit_with(spec = .fac_spec(constraint = "sum_to_zero")),
               "constraint")
  expect_error(fit_with(spec = .fac_spec(prior = prior_pc(1, 0.01))),
               "prior_normal")
  expect_error(fit_with(spec = .fac_spec(prior = prior_normal(1, 1))),
               "prior_normal")
  expect_error(fit_with(spec = latent_factor(2, unit = "plot",
                                             response = "species")),
               "column 'plot'")
  expect_error(fit_with(spec = latent_factor(7, unit = "site",
                                             response = "species")),
               "at most as many factors")
  expect_error(tulpa(y ~ x, data = d, family = "multinomial",
                     factors = .fac_spec()), "fixed-effect models only")
})

test_that("tulpa(factors =) is the joint lf fit of its arms, row order kept", {
  skip_if_fast()
  d <- .fac_sim(2L, S = 60L, .fac_Lam, .fac_b0, .fac_b1, miss = 0.15)
  fit <- tulpa(y ~ x, data = d, family = "poisson",
               factors = .fac_spec(prior = prior_normal(0, 1.5)),
               control = list(n_threads = 1L))
  expect_s3_class(fit, "tulpa_factor_fit")

  # The same model through the joint door, built from the data by hand.
  lev <- levels(d$species)
  arms <- lapply(lev, function(l) {
    r <- d$species == l
    list(y = d$y[r], n_trials = rep(1L, sum(r)),
         X = cbind("(Intercept)" = 1, x = d$x[r]), family = "poisson",
         phi = 1)
  })
  names(arms) <- lev
  obs_idx <- lapply(lev, function(l) as.integer(d$site[d$species == l]))
  blk <- list(type = "lf", n_latent = 60L, obs_idx = obs_idx,
              sigma_lambda = 1.5)
  ref <- tulpa_nested_laplace_joint(
    responses = arms, prior = list(blk, blk),
    control = list(n_threads = 1L, progress = FALSE, store_Q = TRUE))
  expect_equal(unname(fit$modes), unname(ref$modes), tolerance = 1e-10)

  # Each row's level and unit at the joint fit's posterior centre.
  m <- tulpa:::.nested_grid_latent_means(ref)[1L, ]
  al <- ref$arm_layout
  K <- length(lev)
  L <- matrix(0, K, 2)
  L[, 1] <- m[al$block_start[1] + 60L + seq_len(K)]
  L[2:K, 2] <- m[al$block_start[2] + 60L + seq_len(K - 1L)]
  U <- cbind(m[al$block_start[1] + seq_len(60L)],
             m[al$block_start[2] + seq_len(60L)])
  k <- as.integer(d$species); s <- as.integer(d$site)
  B <- matrix(m[seq_len(2L * K)], K, 2, byrow = TRUE)
  eta <- B[k, 1] + B[k, 2] * d$x + rowSums(L[k, ] * U[s, ])
  expect_equal(fitted(fit), exp(eta), tolerance = 1e-8)

  # Fixed-effect names, the stacked design, and predict() at newdata.
  expect_identical(names(coef(fit))[1:2], c("sp1:(Intercept)", "sp1:x"))
  nd <- d[1:5, ]
  b <- coef(fit)
  kk <- as.integer(nd$species)
  expect_equal(unname(predict(fit, newdata = nd)),
               unname(b[2 * kk - 1] + b[2 * kk] * nd$x), tolerance = 1e-10)
  nd$species <- "spX"
  expect_error(predict(fit, newdata = nd), "spX")

  # Loadings: lower-triangular, positive diagonal, read by stats::loadings().
  expect_identical(dim(loadings(fit)), c(K, 2L))
  expect_identical(loadings(fit)[1, 2], 0)
  expect_true(all(diag(loadings(fit)) > 0))
  sc <- latent_factors(fit)
  expect_identical(nrow(sc), 120L)
  expect_identical(levels(d$site)[sc$observation], sc$unit)

  # Reconstruct each draw independently, including the off-diagonal loading.
  eta_draws <- t(vapply(seq_len(nrow(fit$draws)), function(i) {
    load <- fit$loadings_draws[i, , ]
    score <- fit$.internal$latent_draws[i, , ]
    drop(fit$model_matrix %*% fit$draws[i, ]) +
      rowSums(load[k, ] * score[s, ])
  }, numeric(nrow(d))))
  expect_equal(posterior_linpred(fit), unname(eta_draws))
  pred <- predict(fit, se.fit = TRUE)
  expect_equal(pred$fit, unname(colMeans(eta_draws)))
  expect_equal(pred$se.fit, unname(apply(eta_draws, 2, sd)))
  expect_equal(predict(fit, include_field = FALSE),
               as.numeric(fit$model_matrix %*% coef(fit)))
  expect_equal(posterior_linpred(fit, summary = TRUE)$sd,
               unname(apply(eta_draws, 2, sd)))
  expect_equal(fit$factor_cov, Reduce(`+`, lapply(seq_len(nrow(fit$draws)),
    function(i) tcrossprod(fit$loadings_draws[i, , ]))) / nrow(fit$draws),
    tolerance = 1e-12)
})

test_that("a level-specific constant can identify an effect without an intercept", {
  skip_if_fast()
  set.seed(55)
  d <- expand.grid(site = 1:20, species = c("a", "b"))
  d$x <- rep(1:2, each = 20)
  d$y <- 3 * d$x + rnorm(40)
  fit <- tulpa(y ~ 0 + x, d, family = "gaussian", phi = 1,
               factors = latent_factor(unit = "site", response = "species"),
               control = list(n_draws = 100L, n_threads = 1L))
  expect_identical(fit$fixed_names, c("a:x", "b:x"))
  expect_equal(unname(fit$model_matrix), cbind(d$x * (d$species == "a"),
                                               d$x * (d$species == "b")))
  expect_true(all(fit$loadings_draws[, 1, 1] >= 0))
  expect_equal(dim(posterior_linpred(fit, ndraws = 1)), c(1L, 40L))
  expect_equal(dim(simulate(fit, nsim = 2L)), c(40L, 2L))
})

test_that("tulpa(factors =) masks an NA response row: the fit of the observed rows", {
  skip_if_fast()
  d <- .fac_sim(5L, S = 30L, .fac_Lam, .fac_b0, .fac_b1)
  na <- c(4L, 57L, 101L)
  d_na <- d; d_na$y[na] <- NA
  set.seed(11)
  fit_na <- tulpa(y ~ x, data = d_na, family = "poisson",
                  factors = .fac_spec(), control = list(n_threads = 1L))
  set.seed(11)
  fit_drop <- tulpa(y ~ x, data = d[-na, ], family = "poisson",
                    factors = .fac_spec(), control = list(n_threads = 1L))
  # The masked rows add no likelihood term and no Hessian entry, so the
  # stored precision, and with it every seeded draw, is the dropped fit's.
  expect_equal(fit_na$log_marginal, fit_drop$log_marginal, tolerance = 1e-8)
  expect_equal(unname(fit_na$modes), unname(fit_drop$modes), tolerance = 1e-8)
  expect_equal(fit_na$loadings, fit_drop$loadings, tolerance = 1e-8)
  expect_equal(coef(fit_na), coef(fit_drop), tolerance = 1e-8)
  expect_equal(fit_na$fitted_eta[, -na, drop = FALSE], fit_drop$fitted_eta,
               tolerance = 1e-8)
  # The masked rows still read their linear predictor off the posterior.
  expect_true(all(is.finite(fit_na$fitted_eta[, na])))
})

test_that("tulpa(factors =) recovers Lambda Lambda' of a two-factor model", {
  skip_if_fast()
  d <- .fac_sim(1L, S = 150L, .fac_Lam, .fac_b0, .fac_b1, miss = 0.1)
  fit <- tulpa(y ~ x, data = d, family = "poisson", factors = .fac_spec(),
               control = list(n_threads = 1L))
  C_true <- tcrossprod(.fac_Lam)
  err <- norm(fit$factor_cov - C_true, "F") / norm(C_true, "F")
  expect_lt(err, 0.25)
  low <- lower.tri(C_true, diag = TRUE)
  expect_gt(cor(fit$factor_cov[low], C_true[low]), 0.95)
})

test_that("tulpa(factors =): Lambda Lambda' recovery and coverage over seeds", {
  skip_if_not_slow()
  C_true <- tcrossprod(.fac_Lam)
  low <- lower.tri(C_true, diag = TRUE)
  out <- t(vapply(1:10, function(seed) {
    d <- .fac_sim(seed, S = 150L, .fac_Lam, .fac_b0, .fac_b1, miss = 0.1)
    fit <- tulpa(y ~ x, data = d, family = "poisson", factors = .fac_spec(),
                 control = list(n_threads = 1L))
    cd <- apply(fit$loadings_draws, 1, function(L) tcrossprod(L)[low])
    q <- apply(cd, 1, stats::quantile, c(0.025, 0.975))
    ct <- C_true[low]
    c(err = norm(fit$factor_cov - C_true, "F") / norm(C_true, "F"),
      slope = unname(stats::coef(stats::lm(fit$factor_cov[low] ~ 0 + ct))),
      cover = mean(q[1, ] <= ct & ct <= q[2, ]))
  }, numeric(3)))
  expect_lt(mean(out[, "err"]), 0.27)
  expect_gt(mean(out[, "slope"]), 0.88)
  expect_lt(mean(out[, "slope"]), 1.05)
  expect_gt(mean(out[, "cover"]), 0.88)
})

test_that("tulpa(factors =) says so when it conditions an unsupplied dispersion", {
  skip_if_fast()
  set.seed(3)
  S <- 40L
  u <- rnorm(S)
  d <- expand.grid(site = factor(seq_len(S)), species = factor(c("a", "b")))
  d$x <- rnorm(S)[d$site]
  d$y <- 0.3 * d$x + c(0.8, 0.5)[d$species] * u[d$site] +
    rnorm(nrow(d), sd = 0.5)
  spec <- latent_factor(unit = "site", response = "species")
  only <- tulpa(y ~ 0, data = d, family = "gaussian", phi = 0.25,
                factors = spec, control = list(n_threads = 1L))
  expect_no_warning(expect_length(coef(only), 0L))
  expect_equal(predict(only), colMeans(posterior_linpred(only)))
  expect_equal(predict(only, include_field = FALSE), numeric(nrow(d)))
  expect_equal(unname(posterior_linpred(only, newdata = d, ndraws = 2L)),
               matrix(0, 2L, nrow(d)))
  expect_no_warning(expect_equal(dim(confint(only)), c(0L, 2L)))
  expect_warning(
    tulpa(y ~ x, data = d, family = "gaussian", factors = spec,
          control = list(n_threads = 1L)),
    "`phi` not supplied; conditioning on phi = 1")
  expect_no_warning(
    tulpa(y ~ x, data = d, family = "gaussian", phi = 0.25, factors = spec,
          control = list(n_threads = 1L)))
})
