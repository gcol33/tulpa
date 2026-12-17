# A field in the call is in the fitted model, or the call is refused: no
# backend builds its linear predictor without a spatial field it was handed,
# and a named backend replaced for a temporal field is reported.

field_carriage_data <- function() {
  set.seed(3)
  n <- 60L
  d <- data.frame(x = rnorm(n), g = factor(rep(1:6, 10)),
                  region = rep(1:8, length.out = n), time = rep(1:10, 6),
                  lon = runif(n), lat = runif(n))
  d$y <- rpois(n, exp(0.3 + 0.5 * d$x + rep_len(c(-1, 1), 8)[d$region]))
  W <- matrix(0, 8, 8)
  for (i in 1:7) W[i, i + 1L] <- W[i + 1L, i] <- 1
  list(d = d, W = W)
}

fit_recording_warnings <- function(...) {
  w <- character()
  fit <- withCallingHandlers(
    suppressMessages(tulpa(...)),
    warning = function(cond) {
      w <<- c(w, conditionMessage(cond))
      invokeRestart("muffleWarning")
    })
  list(fit = fit, warnings = w)
}

test_that("the spatial capability covers every registered backend", {
  carries <- vapply(names(tulpa:::BACKEND_REGISTRY),
                    tulpa:::.backend_carries_spatial, logical(1))
  expect_true(all(carries[c("hmc", "sghmc", "sgld", "mclmc", "smc", "vi",
                            "ess", "gibbs", "laplace", "nested_laplace",
                            "nested_laplace_joint", "spde")]))
  expect_false(any(carries[c("eb", "agq", "re_cov_nested", "re_cov_gibbs",
                             "ep", "mala", "imh_laplace", "pathfinder")]))
  expect_false(tulpa:::.backend_carries_spatial("no_such_backend"))
})

test_that("a backend with no field channel refuses a spatial field", {
  fx <- field_carriage_data()
  sp <- spatial_car(fx$W, group_var = "region")
  for (mode in c("eb", "agq", "re_cov_nested", "re_cov_gibbs")) {
    expect_error(
      suppressWarnings(tulpa(y ~ x + (1 | g) + spatial(region), fx$d,
                             family = "poisson", mode = mode, spatial = sp)),
      sprintf("spatial field is not carried by backend '%s'", mode))
  }
  expect_error(
    suppressWarnings(tulpa(y ~ x + (1 | g), fx$d, family = "poisson",
                           mode = "eb",
                           spatial = spatial_gp(~ lon + lat, nn = 5L))),
    "spatial field is not carried by backend 'eb'")
})

test_that("mode = 'spde' needs an SPDE field", {
  fx <- field_carriage_data()
  expect_error(tulpa(y ~ x, fx$d, family = "poisson", mode = "spde"),
               "fits a spatial_spde\\(\\) field; this call has no spatial field")
  expect_error(
    tulpa(y ~ x + spatial(region), fx$d, family = "poisson", mode = "spde",
          spatial = spatial_car(fx$W, group_var = "region")),
    "fits a spatial_spde\\(\\) field; the spatial field here is 'car'")
})

test_that("the SPDE NUTS route names the families it takes", {
  skip_if_not_installed("tulpaMesh")
  fx <- field_carriage_data()
  fx$d$yl <- exp(fx$d$x)
  ss <- spatial_spde(~ lon + lat, data = fx$d)
  expect_error(
    suppressWarnings(tulpa(yl ~ x, fx$d, family = "lognormal", mode = "exact",
                           spatial = ss)),
    "SPDE NUTS engine supports family .*got 'lognormal'")
})

test_that("a named backend replaced for a temporal field is reported", {
  skip_on_cran()
  fx <- field_carriage_data()
  tp <- temporal_rw1("time")
  for (mode in c("eb", "ep")) {
    res <- fit_recording_warnings(y ~ x, fx$d, family = "poisson", mode = mode,
                                  temporal = tp)
    expect_identical(res$fit$backend, "nested_laplace")
    expect_identical(res$fit$mode_overridden$requested, mode)
    expect_true(any(grepl(sprintf("mode = '%s' was overridden", mode),
                          res$warnings, fixed = TRUE)))
  }
  res <- fit_recording_warnings(y ~ x, fx$d, family = "poisson",
                                mode = "laplace", temporal = tp)
  expect_identical(res$fit$backend, "nested_laplace")
  expect_false(any(grepl("was overridden", res$warnings, fixed = TRUE)))
  res <- fit_recording_warnings(y ~ x, fx$d, family = "poisson",
                                mode = "structured", temporal = tp)
  expect_false(any(grepl("was overridden", res$warnings, fixed = TRUE)))
})

test_that("the joint door named with a temporal field is the door that runs", {
  skip_on_cran()
  fx <- field_carriage_data()
  res <- fit_recording_warnings(y ~ x, fx$d, family = "poisson",
                                mode = "nested_laplace_joint",
                                temporal = temporal_rw1("time"))
  expect_identical(res$fit$backend, "nested_laplace_joint")
  expect_null(res$fit$mode_overridden)
  ref <- fit_recording_warnings(y ~ x, fx$d, family = "poisson",
                                mode = "nested_laplace",
                                temporal = temporal_rw1("time"))
  expect_equal(unname(coef(res$fit)[1:2]), unname(coef(ref$fit)[1:2]),
               tolerance = 1e-3)
})
