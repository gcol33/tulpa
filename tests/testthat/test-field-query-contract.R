test_that("a spatial sampler receives exactly the fitted neighbours", {
  d <- data.frame(x = c(0, 1, 0, 1), y = c(1, 0, 2, 0))
  X <- model.matrix(~ x, d)
  sv <- tulpa:::validate_svc(spatial_svc(~ x + y), d, X)
  packed <- tulpa:::.svc_sampler_spec(sv, X)
  expect_identical(packed$nn, sv$neighbor_info$k)
  expect_identical(packed$nn_idx, sv$neighbor_info$nn_idx)
  expect_identical(packed$nn_dist, sv$neighbor_info$nn_dist)
})

test_that("spatial specifications check neighbour counts and range anchors", {
  expect_error(spatial_gp(~ x + y, nn = 1.5), "`nn`")
  expect_error(spatial_svc(~ x + y, nn = 1.5), "`nn`")
  expect_error(tulpa:::.st_spatial_block("nngp", 1:3, NULL, cbind(1:3, 3:1),
                                         1.5, 0L, NULL, NULL, NULL), "`nn`")
  ms <- function(...) suppressMessages(spatial_multiscale(~ x + y, ...))
  expect_error(ms(nn_local = 1.5), "`nn_local`")
  expect_error(ms(nn_regional = Inf), "`nn_regional`")
  expect_error(ms(range_local = c(0, 0.5)), "`range_local`")
  expect_error(ms(range_regional = c(2, Inf)), "`range_regional`")
})

test_that("varying coefficients retain their kernel and select whole columns", {
  expect_error(spatial_svc(~ x + y, terms = 1.5), "terms")
  expect_error(temporal_tvc("t", terms = 1.5), "terms")
  d <- data.frame(x = c(0, 1, 0), y = c(1, 0, 2))
  for (approx in c("nngp", "hsgp")) {
    sv <- tulpa:::validate_svc(
      spatial_svc(~ x + y, approx = approx, cov = "matern", nu = 2.5, m = 3),
      d, model.matrix(~ x, d))
    fit <- structure(list(spatial = sv, .internal = list(
      svc_draws = array(1:6, c(2, 3, 1)))), class = "tulpa_fit")
    expect_identical(tulpa:::.spatial_cov_label(svc(fit)),
                     tulpa:::.spatial_cov_label(sv))
  }
})

test_that("a new NNGP location has one value per draw across repeated rows", {
  d <- data.frame(x = 0:2, y = 2:0)
  sp <- validate_gp(spatial_gp(~ x + y, nn = 1L, scale_coords = FALSE), d)
  field <- function(nd) tulpa:::.field_at(
    list(spatial = sp), list(theta = cbind(sigma2 = 1, phi_gp = 1)), nd,
    matrix(1:12, 4), rep(1L, 4), TRUE,
    list(kind = "nngp", spec = sp, prefix = "", block = list()))
  set.seed(87)
  v <- field(data.frame(x = c(4, 0, 4), y = c(2, 2, 2)))
  expect_identical(v[, 1], v[, 3])
  expect_equal(v[, 2], 1:4)
  expect_error(field(data.frame(x = Inf, y = 0)), "non-finite")
})

.query_path <- function(type, times, n, kernel = 0L, draw = TRUE, ...) {
  q <- list(exact = rep(-1L, length(times)), pos = times,
            group = integer(length(times)))
  args <- list(field = matrix(0, n, 2), n_times = 2L, structure = type,
               tau = rep(1, n), rho = numeric(), sigma2 = rep(1, n),
               phi = rep(1, n), time_values = c(0, 1), cov_type = kernel,
               nu = 1.5, period = 1, query = q, draw = draw)
  do.call(tulpa:::cpp_temporal_field_rows, utils::modifyList(args, list(...)))
}

test_that("predicted times share the joint conditional covariance", {
  times <- c(0.75, 0.25, 0.75)
  set.seed(44)
  for (model in c("rw1", "exponential", "matern")) {
    if (model == "rw1") {
      P <- .query_path("rw1", times, 8192L)
      C <- outer(times, times, pmin) - tcrossprod(times)
    } else {
      P <- .query_path("gp", times, 8192L, as.integer(model == "matern"))
      kernel <- function(x, y) {
        h <- abs(outer(x, y, "-"))
        if (model == "matern") (1 + sqrt(3) * h) * exp(-sqrt(3) * h)
        else exp(-h)
      }
      K <- kernel(times, 0:1)
      C <- kernel(times, times) - K %*% solve(kernel(0:1, 0:1), t(K))
    }
    expect_identical(P[, 1], P[, 3], label = model)
    expect_lt(max(abs(stats::cov(P) - C)), 0.05 * max(C), label = model)
  }
})

test_that("multi-step forecasts preserve the joint innovation covariance", {
  set.seed(91)
  n <- 8192L
  # With zero initial conditions, the level is a weighted sum of innovations.
  # For RW2 the weights count down to one, and for AR1 they are powers of rho.
  for (type in c("rw2", "ar1")) {
    rho <- -0.65
    P <- .query_path(type, c(4, 2, 4), n, rho = rep(rho, n))
    loading <- if (type == "rw2") rbind(3:1, c(1, 0, 0))
               else rbind(rho^(2:0), c(1, 0, 0))
    target <- tcrossprod(loading)
    expect_identical(P[, 1], P[, 3])
    expect_lt(max(abs(stats::cov(P[, 1:2]) - target)), 0.05 * max(target))
  }
})

test_that("temporal queries validate vector lengths and positions", {
  expect_error(.query_path("gp", 0.3, 1L, phi = c(1, 2)), "hyperparameter")
  expect_error(.query_path("rw1", 0.3, 1L, query = list(pos = c(0.3, 0.4))),
               "one entry")
  expect_error(.query_path("gp", 0.3, 1L, phi = -1), "positive")
  expect_error(.query_path("rw1", 0.3, 1L, tau = -1), "positive")
  expect_error(.query_path("gp", 0.3, 1L, time_values = c(1, 0)), "increasing")
  info <- list(time_var = "t", structure = "gp", level_values = 0:1, n_times = 2L)
  expect_error(tulpa:::.temporal_query(info, data.frame(t = Inf)), "finite")
  info$level_values <- c(0, 1e-10, 1)
  info$n_times <- 3L
  expect_identical(tulpa:::.temporal_query(info, data.frame(t = 1e-10))$exact, 1L)
})

test_that("dense GP prediction uses the fitted relative diagonal variance", {
  t <- c(0, 1)
  K <- function(d) (1 + sqrt(3) * d) * exp(-sqrt(3) * d)
  w <- c(1, -0.5)
  relative <- 0.1
  hp <- list(temporal_structure = "gp", temporal_gp_time_values = t,
             temporal_gp_cov_type = 1L, temporal_gp_nu = 1.5, temporal_gp_period = 1,
             temporal_gp_relative_nugget = relative,
             temporal_gp_sigma2 = 1, temporal_gp_phi = 1)
  path <- tulpa:::.field_sampler_temporal_path(list(temporal_hyper = hp, n_times = 2L),
                                               list(time_levels = t, time_var = "t"))
  predict_path <- function(draw, n) {
    for_cells <- rep(1L, n)
    tulpa:::.field_temporal_rows(list(path = path), matrix(rep(w, each = n), n),
                                 for_cells, data.frame(t = 0.2), draw)[, 1L]
  }
  k <- K(abs(t - 0.2))
  Kfit <- K(abs(outer(t, t, "-"))) + diag(relative, 2L)
  expect_equal(predict_path(FALSE, 1L), sum(k * solve(Kfit, w)), tolerance = 1e-12)
  set.seed(18)
  target <- 1 + relative - sum(k * solve(Kfit, k))
  expect_lt(abs(var(predict_path(TRUE, 8192L)) / target - 1), 0.05)
})

test_that("a temporal GP forecasts dates in the fitted time units", {
  for (start in list(as.Date("2024-01-01"), as.POSIXct("2024-01-01", tz = "UTC"))) {
    d <- data.frame(t = start + c(0, 2, 4))
    sp <- tulpa:::validate_temporal_gp(temporal_gp("t"), d)
    path <- tulpa:::.field_temporal_path(sp, "gp", 3L, NULL)
    q <- tulpa:::.temporal_query(path$info, data.frame(t = start + c(2, 3)))
    expect_identical(q$exact, c(1L, -1L))
    expect_equal(q$pos, c(0, 0.5))
  }
})

test_that("temporal GP fitting rejects infinite times", {
  expect_error(tulpa:::validate_temporal_gp(
    temporal_gp("t", scale_coords = FALSE), data.frame(t = c(0, 1, Inf))),
    "finite")
})
