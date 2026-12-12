test_that("SVC prior coordinates pass finite differences and the runtime gate", {
  set.seed(193)
  n <- 18L
  d <- data.frame(lon = runif(n), lat = runif(n), x = rnorm(n))
  X <- cbind(1, x = d$x)
  y <- rnorm(n)
  for (approx in c("nngp", "hsgp")) {
    specification <- validate_svc(spatial_svc(~ lon + lat, terms = ~ x,
      nn = 3L, approx = approx), d, X)
    svc <- .svc_sampler_spec(specification, X)
    for (prior in if (approx == "nngp") c("pc", "uniform") else c("pc", "lognormal")) {
      svc$range_prior <- prior
      svc$range_lower <- .02
      svc$range_upper <- 2
      for (coordinate in c("centered", "noncentered")) {
        svc$parameterization <- coordinate
        r <- tulpa:::cpp_test_field_coordinates(y, X, svc_spec = svc)
        expect_true(r$verified)
        expect_equal(r$gradient, r$numerical, tolerance = 3e-5)
        expect_equal(r$prior_gradient, r$numerical_prior, tolerance = 3e-5)
        if (prior == "uniform") expect_equal(r$stored[4L], r$x[4L])
      }
    }
  }
})

test_that("bilinear factor scores and their constraint match a dense Gaussian prior", {
  set.seed(194)
  n <- 12L
  y <- rnorm(n)
  X <- matrix(1, n, 1L)
  for (constraint in 0:1) {
    specification <- list(n_factors = 1L, constraint = constraint)
    r <- tulpa:::cpp_test_field_coordinates(y, X, latent_spec = specification)
    q <- r$x
    beta <- q[1L]
    loading <- exp(q[2L])
    raw <- q[-(1:2)]
    scores <- raw - if (constraint == 0L) mean(raw) else raw[1L]
    expected <- -.5 * beta^2 / 2.5^2 + q[2L] - loading - .5 * sum(raw^2) -
      .5 * sum((y - beta - loading * scores)^2) - .5 * n * log(2 * pi)
    expect_equal(r$raw_lp, expected, tolerance = 1e-10)
    expect_true(r$verified)
    expect_equal(r$gradient, r$numerical, tolerance = 2e-5)
  }
})

test_that("sigma-scale factor scores carry a proper prior on their level", {
  # The likelihood reads the scores only through their constrained column, so
  # the level of the raw scores (their mean under sum_to_zero, the first
  # unit's score under first_zero) is free of the data. The prior has to
  # carry it, or the posterior is improper along it; the term it adds is
  # independent of the constrained scores, whose posterior is unchanged.
  set.seed(195)
  n <- 12L
  y <- rnorm(n)
  X <- matrix(1, n, 1L)
  for (constraint in 0:1) {
    specification <- list(n_factors = 1L, constraint = constraint,
                          bilinear = FALSE)
    r <- tulpa:::cpp_test_field_coordinates(y, X, latent_spec = specification)
    q <- r$x
    beta <- q[1L]
    sigma <- exp(q[2L])
    raw <- q[-(1:2)]
    level <- if (constraint == 0L) mean(raw) else raw[1L]
    scores <- raw - level
    level_weight <- if (constraint == 0L) n else 1
    expected <- -.5 * beta^2 / 2.5^2 + q[2L] - sigma -
      .5 * (sum(scores^2) + level_weight * level^2) -
      .5 * sum((y - beta - sigma * scores)^2) - .5 * n * log(2 * pi)
    expect_equal(r$raw_lp, expected, tolerance = 1e-10)
    expect_true(r$verified)
    expect_equal(r$gradient, r$numerical, tolerance = 2e-5)

    shifted <- q
    shifted[-(1:2)] <- raw + 3
    r2 <- tulpa:::cpp_test_field_coordinates(y, X, latent_spec = specification,
                                             point = shifted,
                                             native_point = FALSE)
    expect_equal(r2$raw_lp - r$raw_lp,
                 -.5 * level_weight * ((level + 3)^2 - level^2),
                 tolerance = 1e-10)
  }
})
