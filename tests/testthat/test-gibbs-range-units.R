test_that("Gibbs multiscale range priors are the exact sampler's and the nested blocks'", {
  skip_on_cran_budget()
  set.seed(119)
  d <- data.frame(lon = runif(30), lat = runif(30), x = rnorm(30))
  ms <- suppressMessages(validate_gp(spatial_multiscale(
    ~ lon + lat, range_local = c(0.2, 1), range_regional = c(1, 10)), d))
  local_mocked_bindings(
    cpp_pg_binomial_gibbs_multiscale_gp = function(...) list(...),
    .pg_as_chain = function(raw, ...) raw,
    .package = "tulpa")
  gibbs <- tulpa:::dispatch_gibbs_spatial(
    rep(0L, nrow(d)), rep(1L, nrow(d)), model.matrix(~ x, d),
    rep(0L, nrow(d)), 0L, ms, "binomial", iter = 10L, warmup = 5L)
  hmc <- tulpa:::.msgp_sampler_spec(ms)
  # Each scale's range: the PC prior anchored at the scale's lower bound, on
  # phi = range / 2, with the anchor probability the other routes use.
  expect_equal(c(gibbs$prior_phi_local_U, gibbs$prior_phi_regional_U),
               c(hmc$range_local_lower, hmc$range_regional_lower))
  expect_equal(c(gibbs$prior_phi_local_alpha, gibbs$prior_phi_regional_alpha),
               c(hmc$range_local_prior_alpha, hmc$range_regional_prior_alpha))
  expect_equal(c(gibbs$prior_sigma_local_U, gibbs$prior_sigma_local_alpha,
                 gibbs$prior_sigma_regional_U, gibbs$prior_sigma_regional_alpha),
               c(hmc$sigma2_local_prior_U, hmc$sigma2_local_prior_alpha,
                 hmc$sigma2_regional_prior_U, hmc$sigma2_regional_prior_alpha))
  expect_equal(c(gibbs$phi_local_init, gibbs$phi_regional_init), c(0.3, 2.75))
})

test_that("Gibbs NNGP routes sample under the sigma anchors spatial_gp() states", {
  skip_on_cran_budget()
  set.seed(120)
  d <- data.frame(lon = runif(20), lat = runif(20), x = rnorm(20))
  gp <- suppressMessages(validate_gp(spatial_gp(
    ~ lon + lat, sigma_prior_U = 3, sigma_prior_alpha = 0.05), d))
  local_mocked_bindings(
    cpp_pg_binomial_gibbs_gp = function(...) list(...),
    cpp_pg_binomial_gibbs_gp_rsr = function(...) list(...),
    .pg_as_chain = function(raw, ...) raw,
    .package = "tulpa")
  X <- model.matrix(~ x, d)
  args <- list(rep(0L, 20), rep(1L, 20), X, rep(0L, 20), 0L, gp, "binomial",
               iter = 10L, warmup = 5L)
  plain <- do.call(tulpa:::dispatch_gibbs_spatial, args)
  expect_equal(c(plain$prior_sigma_gp_U, plain$prior_sigma_gp_alpha), c(3, 0.05))
  gp$rsr <- TRUE
  args[[6L]] <- gp
  restricted <- do.call(tulpa:::dispatch_gibbs_spatial, args)
  expect_equal(c(restricted$prior_sigma_gp_U, restricted$prior_sigma_gp_alpha),
               c(3, 0.05))
})

test_that("Gibbs NNGP routes sample the range under the exact sampler's PC prior", {
  skip_on_cran_budget()
  set.seed(121)
  # Coordinates in metres, left unscaled: the prior is anchored on the
  # locations' own extent, as on the other routes, never on a fixed box.
  d <- data.frame(lon = runif(20, 0, 5e4), lat = runif(20, 0, 5e4),
                  x = rnorm(20))
  gp <- suppressMessages(validate_gp(spatial_gp(~ lon + lat,
                                                scale_coords = FALSE), d))
  local_mocked_bindings(
    cpp_pg_binomial_gibbs_gp = function(...) list(...),
    cpp_pg_binomial_gibbs_gp_rsr = function(...) list(...),
    .pg_as_chain = function(raw, ...) raw,
    .package = "tulpa")
  X <- model.matrix(~ x, d)
  args <- list(rep(0L, 20), rep(1L, 20), X, rep(0L, 20), 0L, gp, "binomial",
               iter = 10L, warmup = 5L)
  hmc <- tulpa:::.gp_sampler_spec(gp)
  for (rsr in c(FALSE, TRUE)) {
    gp$rsr <- rsr
    args[[6L]] <- gp
    gibbs <- do.call(tulpa:::dispatch_gibbs_spatial, args)
    expect_equal(c(gibbs$prior_phi_U, gibbs$prior_phi_alpha),
                 c(hmc$phi_prior_U, hmc$phi_prior_alpha))
    expect_equal(gibbs$prior_range_dim, 2)
    expect_gt(gibbs$phi_gp_init, 1e3)
  }
})
