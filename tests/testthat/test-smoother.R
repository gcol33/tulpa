# Covariate smoothers s(x) (gcol33/tulpa C2): an RW2/RW1 GMRF over the binned
# covariate, integrated by the nested-Laplace temporal kernels. Recovery anchor:
# the fitted smooth must track a known nonlinear function at the nodes.

# No block in this file reads the outer Pareto-k diagnostic. It runs after the
# grid integration with the RNG state restored, so turning it off leaves the
# fitted smooth unchanged and drops its importance-sample inner solves.
.sm_ctl <- list(diagnose_k = FALSE)

skip_on_cran_budget()

test_that("the parser strips s() from the fixed formula and records the call", {
  skip_on_cran_budget()
  p <- tulpa_parse_formula(y ~ x1 + s(elev) + s(prec, k = 15) + (1 | g))
  expect_equal(p$n_smooth_terms, 2L)
  fx <- attr(stats::terms(p$fixed_formula), "term.labels")
  expect_equal(fx, "x1")
  expect_equal(p$n_re_terms, 1L)
})

test_that(".smooth_block_from_call bins and validates", {
  skip_on_cran_budget()
  d <- data.frame(x = seq(-1, 1, length.out = 200), z = letters[1:4])

  b <- tulpa:::.smooth_block_from_call(quote(s(x)), d, globalenv())
  expect_equal(b$block$type, "rw2")
  expect_equal(b$block$n_times, 30L)
  expect_equal(length(b$block$temporal_idx), 200L)
  expect_true(all(b$block$temporal_idx >= 1L & b$block$temporal_idx <= 30L))
  expect_equal(length(b$meta$nodes), 30L)

  # Few unique values: nodes at the sorted unique values.
  d2 <- data.frame(x = rep(1:5, 40))
  b2 <- tulpa:::.smooth_block_from_call(quote(s(x, k = 30)), d2, globalenv())
  expect_equal(b2$block$n_times, 5L)
  expect_equal(b2$meta$nodes, 1:5)

  # Few unique values that are not equally spaced are binned, since the walk
  # is one over equally spaced nodes.
  d4 <- data.frame(x = rep(c(0, 1, 2, 10), 50))
  b4 <- tulpa:::.smooth_block_from_call(quote(s(x, k = 6)), d4, globalenv())
  expect_equal(b4$block$n_times, 6L)
  expect_equal(diff(b4$meta$nodes), rep(10 / 6, 5))

  # Options.
  b3 <- tulpa:::.smooth_block_from_call(quote(s(x, k = 10, structure = "rw1")),
                                        d, globalenv())
  expect_equal(b3$block$type, "rw1")
  expect_equal(b3$block$n_times, 10L)

  expect_error(tulpa:::.smooth_block_from_call(quote(s(z)), d, globalenv()),
               "numeric")
  expect_error(tulpa:::.smooth_block_from_call(quote(s(x, k = 2)), d, globalenv()),
               "k")
  expect_error(
    tulpa:::.smooth_block_from_call(quote(s(x, structure = "spline")), d,
                                    globalenv()),
    "rw")
})

test_that("the covariate of s() is evaluated at new data as it was at the fit", {
  skip_on_cran_budget()
  local({
    shift <- 2
    d <- data.frame(x = seq(0, 1, length.out = 50))
    b <- tulpa:::.smooth_block_from_call(quote(s(x + shift, k = 10)), d,
                                         environment())
    expect_identical(tulpa:::.smooth_node_at(b$meta, d, environment()),
                     b$meta$idx)
  })
})

test_that("unsupported smoother combinations error clearly", {
  skip_on_cran_budget()
  d <- data.frame(x = runif(60), time = rep(1:10, 6),
                  lon = rnorm(60), lat = rnorm(60))
  d$y <- rbinom(60, 1, 0.5)

  # ModelData sampler backends do not thread smoother blocks.
  expect_error(
    tulpa(y ~ s(x), data = d, family = "binomial", mode = "vi"),
    "ModelData")
  # An SPDE field runs its own integrator.
  expect_error(
    tulpa(y ~ s(x), data = d, family = "binomial",
          spatial = spatial_spde(~ lon + lat, data = d)),
    "'spde' field")

  # smooth_effects on a smooth-free fit.
  plain <- structure(list(family = "poisson"), class = "tulpa_fit")
  expect_error(smooth_effects(plain), "no s\\(")
})

skip_on_cran()

test_that("s(x) routes through nested Laplace and recovers a sin curve", {
  skip_on_cran()
  set.seed(71)
  n <- 500L
  d <- data.frame(x = runif(n, -2, 2))
  f <- function(x) sin(2 * x)
  d$y <- rpois(n, exp(0.4 + f(d$x)))

  fit <- tulpa(y ~ s(x, k = 25), data = d, family = "poisson", control = .sm_ctl)
  expect_s3_class(fit, "tulpa_fit")
  expect_equal(fit$backend, "nested_laplace")
  expect_match(fit$selection_reason, "smoother")

  sm <- smooth_effects(fit)
  expect_s3_class(sm, "data.frame")
  expect_equal(nrow(sm), 25L)
  expect_true(all(is.finite(sm$estimate)))

  # The RW2 smooth is identified up to the level absorbed by the intercept;
  # compare centered shapes.
  f_true <- f(sm$x) - mean(f(sm$x))
  f_hat  <- sm$estimate - mean(sm$estimate)
  expect_gt(stats::cor(f_hat, f_true), 0.95)
  expect_lt(mean(abs(f_hat - f_true)), 0.25)
})

test_that("s(x) works alongside fixed effects for a gaussian response", {
  skip_on_cran()
  set.seed(73)
  n <- 400L
  d <- data.frame(x = runif(n, 0, 1), z = rnorm(n))
  d$y <- 0.5 + 0.8 * d$z + cos(2 * pi * d$x) + rnorm(n, 0, 0.5)

  fit <- tulpa(y ~ z + s(x, k = 20), data = d, family = "gaussian", phi = 0.25,
               control = .sm_ctl)
  cf <- coef(fit)
  expect_lt(abs(cf[["z"]] - 0.8), 0.1)

  sm <- smooth_effects(fit)
  f_true <- cos(2 * pi * sm$x) - mean(cos(2 * pi * sm$x))
  expect_gt(stats::cor(sm$estimate - mean(sm$estimate), f_true), 0.95)
})

test_that("two smoothers fit through the joint multi-block path", {
  skip_on_cran()
  set.seed(79)
  n <- 500L
  d <- data.frame(x1 = runif(n, -2, 2), x2 = runif(n, -2, 2))
  f1 <- function(x) sin(2 * x); f2 <- function(x) 0.5 * x^2 - 0.7
  d$y <- rpois(n, exp(0.3 + f1(d$x1) + f2(d$x2)))

  fit <- tulpa(y ~ s(x1, k = 15) + s(x2, k = 15), data = d, family = "poisson",
               control = .sm_ctl)
  expect_equal(fit$backend, "nested_laplace")

  s1 <- smooth_effects(fit, 1L)
  s2 <- smooth_effects(fit, 2L)
  expect_gt(stats::cor(s1$estimate, f1(s1$x)), 0.9)
  expect_gt(stats::cor(s2$estimate, f2(s2$x)), 0.9)
})

test_that("a smoother shares the nested stack with a spatial_gp() field", {
  skip_on_cran()
  set.seed(81)
  n <- 300L
  d <- data.frame(x = runif(n, -2, 2), lon = runif(n), lat = runif(n))
  f <- function(x) sin(2 * x)
  d$y <- rpois(n, exp(0.3 + f(d$x) + 0.5 * sin(3 * d$lon)))

  # The NNGP neighbour count sets how closely the field approximates a full GP;
  # the shared-stack routing and the covariate smooth read off this fit hold at
  # six neighbours as at the default.
  fit <- suppressWarnings(
    tulpa(y ~ s(x, k = 15), data = d, family = "poisson",
          spatial = spatial_gp(~ lon + lat, nn = 6), control = .sm_ctl))
  expect_equal(fit$backend, "nested_laplace")

  sm <- smooth_effects(fit)
  expect_gt(stats::cor(sm$estimate, f(sm$x)), 0.9)
})

test_that("smooth_effects() reads the smoother's block when random effects follow it", {
  skip_on_cran()
  set.seed(3)
  d <- data.frame(x = runif(400, -2, 2), g = factor(sample(1:8, 400, TRUE)))
  b <- rnorm(8) * 0.7
  d$y <- rpois(400, exp(0.3 + sin(2 * d$x) + b[d$g]))
  fit <- suppressWarnings(tulpa(y ~ s(x, k = 10) + (1 | g), data = d,
                                family = "poisson"))
  sm <- smooth_effects(fit)
  # Measured: 0.99 at the smoother's block, -0.32 at the random effects'.
  expect_gt(cor(sm$estimate, sin(2 * sm$x)), 0.95)
})

test_that("smooth_effects() names the covariate it has no smoother on", {
  fit <- list(smooth_terms = list(list(var = "x"), list(var = "depth")))
  expect_error(smooth_effects(fit, term = "elev"),
               "No smoother on covariate 'elev'. Smoothed covariates: x, depth.",
               fixed = TRUE)
  expect_error(smooth_effects(fit, term = c("x", "depth")),
               "No smoother on covariate 'x', 'depth'", fixed = TRUE)
})
