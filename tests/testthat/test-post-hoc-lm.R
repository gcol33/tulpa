# post_hoc_lm(): the bootstrap places each resample's coefficients by name and
# reads the interval off a pair of probabilities.

test_that("a resample that loses a factor level leaves that coefficient missing", {
  set.seed(1)
  d <- data.frame(tr = rnorm(12), f = factor(c(rep("a", 10), "b", "c")))
  d$y <- 0.5 * d$tr + rnorm(12)
  set.seed(1)
  fit <- post_hoc_lm(y ~ tr + f, data = d, n_boot = 50L)
  expect_identical(colnames(fit$boot_coefs), names(coef(fit$lm_fit)))
  expect_true(anyNA(fit$boot_coefs[, "fb"]))
  refit <- !is.na(fit$boot_coefs[, "(Intercept)"])
  expect_gt(sum(refit), 25L)
  expect_true(anyNA(fit$boot_coefs[refit, "fb"]))
  expect_false(anyNA(fit$boot_coefs[refit, "tr"]))
  expect_true(all(is.finite(fit$summary$conf.low)))
  expect_true(all(fit$summary$conf.low <= fit$summary$conf.high))
})

test_that("the interval is the stated pair of bootstrap quantiles", {
  set.seed(2)
  d <- data.frame(x = rnorm(40))
  d$y <- 1 + 0.4 * d$x + rnorm(40)
  set.seed(3)
  fit <- post_hoc_lm(y ~ x, data = d, n_boot = 200L, probs = c(0.05, 0.95))
  q <- apply(fit$boot_coefs, 2L, stats::quantile, probs = c(0.05, 0.95))
  expect_equal(fit$summary$conf.low, unname(q[1L, ]))
  expect_equal(fit$summary$conf.high, unname(q[2L, ]))
  expect_error(post_hoc_lm(y ~ x, data = d, probs = c(0.05, 0.5, 0.95)),
               "two increasing probabilities")
  expect_error(post_hoc_lm(y ~ x, data = d, probs = 0.9),
               "two increasing probabilities")
})

test_that("an aliased coefficient keeps the interval rows aligned by term", {
  set.seed(4)
  d <- data.frame(x = rnorm(30))
  d$x2 <- 2 * d$x
  d$y <- d$x + rnorm(30)
  fit <- post_hoc_lm(y ~ x + x2, data = d, n_boot = 30L)
  expect_identical(fit$summary$term, c("(Intercept)", "x"))
  q <- apply(fit$boot_coefs[, c("(Intercept)", "x")], 2L, stats::quantile,
             probs = c(0.025, 0.975), na.rm = TRUE)
  expect_equal(fit$summary$conf.low, unname(q[1L, ]))
})
