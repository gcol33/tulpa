test_that("Gibbs multiscale range intervals are expressed in physical units", {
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
  expect_equal(c(gibbs$prior_phi_local_lower, gibbs$prior_phi_local_upper,
                 gibbs$prior_phi_regional_lower, gibbs$prior_phi_regional_upper),
                 c(0.1, 0.5, 0.5, 5))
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
