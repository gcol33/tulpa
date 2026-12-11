# Criteria layer: WAIC / PSIS-LOO reproduce the loo package; CPO/LPML/DIC obey
# their defining identities; streaming equals materialized; PIT is uniform under
# a correct model.

make_loglik <- function(S = 300L, N = 80L, seed = 1L) {
  set.seed(seed)
  levels <- stats::rnorm(N, -2, 0.5)
  list(ll = matrix(stats::rnorm(S * N, rep(levels, each = S), 0.3), S, N),
       levels = levels, S = S, N = N)
}

test_that("group must match n_obs", {
  d <- make_loglik(N = 20L)
  expect_error(tulpa_criteria(d$ll, criteria = "loo", group = rep(1L, 19L)),
               "length n_obs")
})

test_that("tulpa_loglik requires dimensions for a generator", {
  expect_error(tulpa_loglik(function(cols) NULL), "n_obs")
  expect_error(tulpa_loglik(identity, 1.5, 4), "n_obs")
  expect_error(tulpa_loglik(identity, 3, 2^31), "n_draws")
  block <- function(cols) matrix(-1, 2L, length(cols))
  expect_error(tulpa_loglik(block, 3.5, 2), "n_obs")
  short <- tulpa_loglik(block, 3, 4)
  expect_error(tulpa_criteria(short, "waic"), "4 rows and 3 columns")
  expect_error(wbic(short), "4 rows and 3 columns")
  valid <- tulpa_loglik(block, 3, 2)
  expect_equal(tulpa_criteria(valid, "waic", chunk_size = 2)$elpd_waic, -3)
})

test_that("tulpa_pit is uniform under a correct continuous model", {
  set.seed(7)
  # Correct model: the predictive CDF at the observation is exactly U(0,1).
  N <- 2000L
  pit <- tulpa_pit(stats::runif(N))
  ks <- suppressWarnings(stats::ks.test(pit, "punif"))
  expect_gt(ks$p.value, 0.01)
  expect_true(all(pit >= 0 & pit <= 1))
})

test_that("tulpa_pit(log_lik =) needs the log-lik and cdf shapes to agree", {
  ll <- matrix(stats::rnorm(20 * 5), 20, 5)
  Fu <- matrix(stats::runif(20 * 4), 20, 4)
  expect_error(tulpa_pit(Fu, log_lik = ll), "numbers of observations")
  expect_error(tulpa_pit(matrix(stats::runif(10 * 5), 10, 5), log_lik = ll),
               "draws \\(rows\\)")
  for (likelihood in list(NULL, ll)) {
    expect_error(tulpa_pit(matrix(0.8, 20, 5), matrix(0.2, 21, 5),
                           log_lik = likelihood), "same number of draws")
  }
})

test_that("aggregate criteria require comparable observed data", {
  fit <- structure(list(y = c(1, 0, 1), N = 3L, log_evidence = -2,
                        tempered_draws = list(log_lik = matrix(-1, 5, 3)),
                        tempered_beta = 1 / log(3)), class = "tulpa_fit")
  other <- fit
  other$y <- rev(1:3)
  for (criterion in c("wbic", "loglik")) {
    expect_error(compare_models(fit, other, criterion = criterion), "same observations")
    expect_equal(nrow(compare_models(fit, fit, criterion = criterion)), 2L)
  }
})

skip_on_cran_budget()

test_that("WAIC matches loo::waic", {
  skip_on_cran_budget()
  skip_if_not_installed("loo")
  d <- make_loglik()
  cr <- tulpa_criteria(d$ll, criteria = "waic")
  lw <- loo::waic(d$ll)
  expect_equal(cr$waic, lw$estimates["waic", "Estimate"], tolerance = 1e-8)
  expect_equal(cr$p_waic, lw$estimates["p_waic", "Estimate"], tolerance = 1e-8)
  expect_equal(cr$elpd_waic, lw$estimates["elpd_waic", "Estimate"],
               tolerance = 1e-8)
  expect_equal(cr$se_elpd_waic, lw$estimates["elpd_waic", "SE"],
               tolerance = 1e-6)
})

test_that("PSIS-LOO matches loo::loo (elpd, p_loo, pareto_k)", {
  skip_on_cran_budget()
  skip_if_not_installed("loo")
  d <- make_loglik()
  cr <- tulpa_criteria(d$ll, criteria = "loo", pointwise = TRUE)
  lo <- suppressWarnings(loo::loo(d$ll, r_eff = NA))
  expect_equal(cr$elpd_loo, lo$estimates["elpd_loo", "Estimate"],
               tolerance = 1e-8)
  expect_equal(cr$p_loo, lo$estimates["p_loo", "Estimate"], tolerance = 1e-8)
  expect_equal(max(abs(cr$pointwise$pareto_k - lo$diagnostics$pareto_k)),
               0, tolerance = 1e-6)
})

test_that("CPO and LPML share the LOO computation", {
  skip_on_cran_budget()
  d <- make_loglik()
  cr <- tulpa_criteria(d$ll, criteria = c("loo", "cpo", "lpml"),
                       pointwise = TRUE)
  expect_equal(cr$lpml, cr$elpd_loo)
  expect_equal(cr$lpml, sum(log(cr$pointwise$cpo)), tolerance = 1e-10)
  expect_equal(cr$pointwise$cpo, exp(cr$pointwise$elpd_loo), tolerance = 1e-12)
})

test_that("DIC obeys its identities and needs loglik_at_mean", {
  skip_on_cran_budget()
  d <- make_loglik()
  cr <- tulpa_criteria(d$ll, criteria = "dic", loglik_at_mean = d$levels)
  expect_equal(cr$dbar, -2 * mean(rowSums(d$ll)), tolerance = 1e-10)
  expect_equal(cr$dhat, -2 * sum(d$levels), tolerance = 1e-10)
  expect_equal(cr$p_dic, cr$dbar - cr$dhat, tolerance = 1e-12)
  expect_equal(cr$dic, cr$dbar + cr$p_dic, tolerance = 1e-12)

  cr_na <- tulpa_criteria(d$ll, criteria = "dic")
  expect_true(is.na(cr_na$dic))
  expect_true(is.na(cr_na$p_dic))
  expect_false(is.na(cr_na$dbar))
})

test_that("streaming over column blocks equals the materialized matrix", {
  skip_on_cran_budget()
  d <- make_loglik(N = 53L)
  full <- tulpa_criteria(d$ll, criteria = c("waic", "loo", "dic"),
                         loglik_at_mean = d$levels)
  gen <- function(cols) d$ll[, cols, drop = FALSE]
  streamed <- tulpa_criteria(
    tulpa_loglik(gen, n_obs = d$N, n_draws = d$S),
    criteria = c("waic", "loo", "dic"), loglik_at_mean = d$levels,
    chunk_size = 5L
  )
  expect_equal(streamed$waic, full$waic, tolerance = 1e-12)
  expect_equal(streamed$elpd_loo, full$elpd_loo, tolerance = 1e-12)
  expect_equal(streamed$dic, full$dic, tolerance = 1e-12)
})

test_that("group = NULL is byte-identical to the ungrouped call", {
  skip_on_cran_budget()
  d <- make_loglik(N = 40L)
  base <- tulpa_criteria(d$ll, criteria = c("waic", "loo", "cpo", "lpml"),
                         pointwise = TRUE)
  same <- tulpa_criteria(d$ll, criteria = c("waic", "loo", "cpo", "lpml"),
                         group = NULL, pointwise = TRUE)
  expect_identical(base$n_obs, same$n_obs)
  expect_null(same$n_groups)
  expect_equal(same$waic, base$waic, tolerance = 0)
  expect_equal(same$elpd_loo, base$elpd_loo, tolerance = 0)
  expect_equal(same$pointwise$pareto_k, base$pointwise$pareto_k, tolerance = 0)
})

test_that("grouped LOGO-CV equals criteria on the hand-aggregated matrix", {
  skip_on_cran_budget()
  d <- make_loglik(N = 60L, seed = 7L)
  # 60 columns -> 12 groups of 5 (each column is one observation within a cell).
  group <- rep(seq_len(12L), each = 5L)
  grouped <- tulpa_criteria(d$ll, criteria = c("waic", "loo", "cpo", "lpml"),
                            group = group, pointwise = TRUE)
  # Hand-aggregate: a fold's joint conditional log-lik is the within-group sum.
  G <- sapply(split(seq_len(60L), group), function(cols) rowSums(d$ll[, cols, drop = FALSE]))
  ref <- tulpa_criteria(G, criteria = c("waic", "loo", "cpo", "lpml"),
                        pointwise = TRUE)
  expect_equal(grouped$n_groups, 12L)
  expect_equal(grouped$n_obs, 60L)
  expect_equal(grouped$waic, ref$waic, tolerance = 1e-12)
  expect_equal(grouped$elpd_loo, ref$elpd_loo, tolerance = 1e-12)
  expect_equal(grouped$se_elpd_loo, ref$se_elpd_loo, tolerance = 1e-12)
  expect_equal(grouped$pointwise$pareto_k, ref$pointwise$pareto_k, tolerance = 1e-12)
  expect_equal(nrow(grouped$pointwise), 12L)
})

test_that("grouped LOO streams over column blocks identically", {
  skip_on_cran_budget()
  d <- make_loglik(N = 57L, seed = 9L)
  group <- ((seq_len(57L) - 1L) %% 9L) + 1L      # 9 interleaved groups
  full <- tulpa_criteria(d$ll, criteria = c("waic", "loo"), group = group)
  gen <- function(cols) d$ll[, cols, drop = FALSE]
  streamed <- tulpa_criteria(
    tulpa_loglik(gen, n_obs = d$N, n_draws = d$S),
    criteria = c("waic", "loo"), group = group, chunk_size = 4L)
  expect_equal(streamed$waic, full$waic, tolerance = 1e-12)
  expect_equal(streamed$elpd_loo, full$elpd_loo, tolerance = 1e-12)
})

test_that("randomized PIT interpolates between the CDF limits", {
  skip_on_cran_budget()
  set.seed(3)
  S <- 200L; N <- 50L
  Fl <- matrix(stats::runif(S * N, 0, 0.4), S, N)
  Fu <- Fl + matrix(stats::runif(S * N, 0, 0.4), S, N)
  pit <- tulpa_pit(Fu, cdf_lower = Fl)
  expect_true(all(pit >= colMeans(Fl) - 1e-9))
  expect_true(all(pit <= colMeans(Fu) + 1e-9))
})

test_that("tulpa_pit(log_lik =) matches the leave-one-out PSIS reference", {
  skip_on_cran_budget()
  old_loo <- function(ll, Fl, Fu) {
    Nn <- ncol(ll); Ss <- nrow(ll); fl <- numeric(Nn); fu <- numeric(Nn)
    for (i in seq_len(Nn)) {
      ps <- tulpa_psis(-ll[, i]); lw <- ps$log_weights
      w <- if (length(lw) == Ss) exp(lw) else rep(1 / Ss, Ss)
      fl[i] <- sum(w * Fl[, i]); fu[i] <- sum(w * Fu[, i])
    }
    u <- stats::runif(Nn); pmin(1, pmax(0, fl + u * (fu - fl)))
  }
  set.seed(3); S <- 200L; N <- 80L
  ll <- matrix(stats::rnorm(S * N, -2, 1), S, N)
  Fl <- matrix(stats::runif(S * N, 0, 0.4), S, N)
  Fu <- Fl + matrix(stats::runif(S * N, 0, 0.6), S, N)
  set.seed(11); ref <- old_loo(ll, Fl, Fu)
  set.seed(11); got <- tulpa_pit(Fu, cdf_lower = Fl, log_lik = ll)
  expect_equal(got, ref, tolerance = 1e-12)
  expect_true(all(got >= 0 & got <= 1))
})

skip_on_cran()

test_that("compare_models computes native WAIC / LOO from a fit's pointwise log-lik", {
  skip_on_cran()
  skip_if_not_installed("loo")
  d1 <- make_loglik(seed = 1L)
  d2 <- make_loglik(seed = 2L)
  d2$ll <- d2$ll + 0.1                              # a slightly better fit
  fit1 <- structure(list(draws = list(log_lik = d1$ll)), class = "tulpa_fit")
  fit2 <- structure(list(draws = list(log_lik = d2$ll)), class = "tulpa_fit")

  cmp_loo <- compare_models(a = fit1, b = fit2, criterion = "loo")
  expect_equal(nrow(cmp_loo), 2L)
  expect_true(all(c("elpd", "se_elpd", "ic", "delta", "weight") %in% names(cmp_loo)))
  expect_equal(cmp_loo$delta[1], 0)                 # best model first, delta 0
  # elpd matches loo::loo on the same pointwise matrix.
  el <- setNames(cmp_loo$elpd, cmp_loo$model)
  expect_equal(el[["a"]], suppressWarnings(loo::loo(d1$ll, r_eff = NA))$
                 estimates["elpd_loo", "Estimate"], tolerance = 1e-8)

  cmp_waic <- compare_models(a = fit1, b = fit2, criterion = "waic")
  ew <- setNames(cmp_waic$elpd, cmp_waic$model)
  expect_equal(ew[["a"]], loo::waic(d1$ll)$estimates["elpd_waic", "Estimate"],
               tolerance = 1e-8)
})

test_that("model_average stacking weights reproduce loo::stacking_weights", {
  skip_on_cran()
  skip_if_not_installed("loo")
  d1 <- make_loglik(seed = 1L); d2 <- make_loglik(seed = 2L)
  fit1 <- structure(list(draws = list(log_lik = d1$ll), fitted = rep(0, d1$N)),
                    class = "tulpa_fit")
  fit2 <- structure(list(draws = list(log_lik = d2$ll), fitted = rep(1, d2$N)),
                    class = "tulpa_fit")
  fitted_fn <- function(f) f$fitted

  avg <- model_average(a = fit1, b = fit2, weights = "loo", fitted_fn = fitted_fn)
  expect_equal(sum(avg$weights), 1, tolerance = 1e-6)

  # Cross-check the stacking weights against loo on the same pointwise elpd.
  lpd <- cbind(
    suppressWarnings(loo::loo(d1$ll, r_eff = NA))$pointwise[, "elpd_loo"],
    suppressWarnings(loo::loo(d2$ll, r_eff = NA))$pointwise[, "elpd_loo"])
  ref <- as.numeric(loo::stacking_weights(lpd))
  expect_equal(unname(avg$weights), ref, tolerance = 1e-3)
})

test_that("model_average pseudo-BMA weights reproduce loo::pseudobma_weights", {
  skip_on_cran()
  skip_if_not_installed("loo")
  d1 <- make_loglik(seed = 1L); d2 <- make_loglik(seed = 2L)
  fit1 <- structure(list(draws = list(log_lik = d1$ll), fitted = rep(0, d1$N)),
                    class = "tulpa_fit")
  fit2 <- structure(list(draws = list(log_lik = d2$ll), fitted = rep(1, d2$N)),
                    class = "tulpa_fit")
  avg <- model_average(a = fit1, b = fit2, weights = "pbma",
                      fitted_fn = function(f) f$fitted)
  lpd <- cbind(
    suppressWarnings(loo::loo(d1$ll, r_eff = NA))$pointwise[, "elpd_loo"],
    suppressWarnings(loo::loo(d2$ll, r_eff = NA))$pointwise[, "elpd_loo"])
  ref <- as.numeric(loo::pseudobma_weights(lpd, BB = FALSE))
  expect_equal(unname(avg$weights), ref, tolerance = 1e-6)
})

test_that("WAIC variance survives a large constant in each log density", {
  ll <- matrix(-1e8 + c(-1, 0, 1), ncol = 1L)
  expect_equal(tulpa_criteria(ll, criteria = "waic")$p_waic, var(ll[, 1]))
})

test_that("comparison rejects different observation sets and row orders", {
  skip_on_cran()
  d <- data.frame(y = 1:12)
  fit <- function(data) tulpa(y ~ 1, data, phi = 1, mode = "laplace")
  full <- fit(d)
  expect_error(compare_models(full, fit(d[1:6, , drop = FALSE])), "same observations")
  expect_error(compare_models(full, fit(d[12:1, , drop = FALSE])), "same observations")
})

test_that("weighted scores remove a whole row including its weight", {
  skip_on_cran()
  d <- data.frame(y = c(1, 0, 1, 0, 20))
  w <- c(1, 2, 1, 2, 0)
  f <- tulpa(y ~ 1, d, weights = w, phi = 1, mode = "laplace")
  unweighted <- f
  unweighted$obs_weights <- NULL
  ll <- pointwise_loglik(f)
  expect_equal(ll, sweep(pointwise_loglik(unweighted), 2, w, "*"))
  cv <- tulpa_kfold(f, d, folds = c(1, 2, 3, 1, 2))
  expect_equal(cv$pointwise[5L], 0)
})

test_that("rare outcomes retain their log probabilities at extreme predictors", {
  skip_on_cran()
  d <- data.frame(y = c(1, 0, 0, 1), off = c(-100, 0, 0, 0))
  for (fam in c("poisson", "binomial")) {
    m <- tulpa(y ~ 1 + offset(off), d, family = fam, mode = "laplace",
               beta_prior = list(mean = 0, sd = .001))
    e <- posterior_linpred(m, seed = 285603L)[, 1]
    ref <- if (fam == "poisson") e - exp(e) else plogis(e, log.p = TRUE)
    expect_equal(as.numeric(pointwise_loglik(m)[, 1]), as.numeric(ref))
  }
})

test_that("model averaging matches multinomial probabilities by class", {
  skip_on_cran()
  d <- data.frame(y = factor(rep(letters[1:3], c(12, 7, 5))))
  a <- tulpa(y ~ 1, d, family = "multinomial", control = list(seed = 1))
  b <- tulpa(y ~ 1, d, family = "multinomial", baseline = "a", control = list(seed = 2))
  m <- model_average(a, b, weights = "waic")
  expect_equal(m$averaged, fitted(a) * m$weights[1] + fitted(b)[, a$classes] * m$weights[2])
})

test_that("model comparisons reject ambiguous model names", {
  a <- list(n_params = 1)
  expect_error(compare_models(a = a, a = a, criterion = "loglik"), "unique model names")
  expect_error(model_average(model2 = a, a), "unique model names")
  expect_error(compare_models(), "at least one")
})

test_that("stacking retains a model that predicts a minority of rows well", {
  fit <- function(score, prediction) structure(list(
    draws = list(log_lik = matrix(rep(score, each = 4), nrow = 4)),
    fitted = rep(prediction, length(score))), class = "tulpa_fit")
  score <- rep(c(0, -8), c(98, 2))
  a <- fit(score, 0)
  b <- fit(-8 - score, 1)
  # Solve the two-component mixture score equation for b's weight.
  expected <- (0.02 - 0.98 * exp(-8)) / (1 - exp(-8))
  for (method in c("waic", "loo")) {
    for (models in list(list(a = a, b = b), list(b = b, a = a))) {
      avg <- do.call(model_average, c(models, list(weights = method,
        fitted_fn = function(f) f$fitted)))
      expect_equal(avg$weights[["b"]], expected, tolerance = 1e-5)
      expect_equal(as.numeric(avg$averaged), rep(expected, 100), tolerance = 1e-5)
    }
  }
})

test_that("model differences survive a large shared observation score", {
  fit <- function(last, shared = -1e18) structure(list(
    draws = list(log_lik = matrix(rep(c(shared, last), each = 4), nrow = 4))),
    class = "tulpa_fit")
  a <- fit(-2)
  b <- fit(-1)
  cmp <- compare_models(a = a, b = b)
  expect_equal(cmp$model, c("b", "a"))
  expect_equal(cmp$delta, c(0, -1))
  for (method in c("pbma", "pbma+")) {
    avg <- function(x, y) {
      set.seed(29)
      model_average(a = x, b = y, weights = method,
                    fitted_fn = function(f) c(0, 0))$weights
    }
    expect_equal(avg(a, b), avg(fit(-2, 0), fit(-1, 0)))
  }
  ll <- cbind(rep(-1e18, 4), c(-2, -1, -1, -2))
  loo <- tulpa_criteria(ll, "loo", pointwise = TRUE)
  expect_equal(loo$p_loo, sum(loo$pointwise$p_loo))
  expect_gt(loo$p_loo, 0)
  ll <- matrix(c(0, 0, -128, -128), ncol = 1)
  expect_equal(tulpa_criteria(ll - 1e18, "loo")$p_loo,
               tulpa_criteria(ll, "loo")$p_loo)
  ps <- tulpa_psis(rep(1e18, 4))
  expect_equal(exp(ps$log_weights), rep(0.25, 4))
  expect_equal(ps$is_ess, 4)
})

test_that("stacking can combine models with complementary zero densities", {
  fit <- function(score) structure(list(
    draws = list(log_lik = matrix(rep(score, each = 4), nrow = 4))),
    class = "tulpa_fit")
  a <- fit(c(0, 0, -Inf))
  b <- fit(c(-Inf, -Inf, 0))
  values <- function(f) rep(1, 3)
  expect_equal(unname(model_average(a, b, fitted_fn = values)$weights),
               c(2/3, 1/3), tolerance = 1e-5)
  expect_error(model_average(a, b, weights = "pbma", fitted_fn = values),
               "finite total score")
  expect_error(model_average(a, a, fitted_fn = values), "zero predictive density")
})
test_that("streamed criteria validate chunk sizes and group IDs", {
  ll <- matrix(-1, 3L, 2L)
  expect_error(tulpa_criteria(ll, chunk_size = 1.5), "chunk_size")
  expect_error(tulpa_criteria(ll, group = c("a", NA)), "every observation")
  expect_error(tulpa_criteria(ll[, FALSE]), "at least one observation")
})

test_that("pseudo-BMA+ weights are a function of the fits and leave the RNG alone", {
  # The Bayesian-bootstrap reweighting is a criteria read like the pointwise
  # log-likelihood's draw subset: repeatable, and RNG-neutral for the caller.
  fit <- function(score) structure(list(
    draws = list(log_lik = matrix(rep(score, each = 4), nrow = 4))),
    class = "tulpa_fit")
  set.seed(3)
  a <- fit(rnorm(40, -1, 0.3))
  b <- fit(rnorm(40, -1.05, 0.3))
  w <- function() model_average(a = a, b = b, weights = "pbma+",
                                fitted_fn = function(f) rep(0, 40))$weights
  set.seed(11)
  before <- .Random.seed
  w1 <- w()
  expect_identical(.Random.seed, before)
  set.seed(12)
  expect_identical(w(), w1)
})
